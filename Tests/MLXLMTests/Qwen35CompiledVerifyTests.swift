// Copyright © 2026 Apple Inc.
//
// Pins the compiled short multi-token step (MTP verification) bit-for-bit
// against the general path: hidden states, every cache entry it writes, and
// the recurrent checkpoint a packed verification restores on rejection.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class Qwen35CompiledVerifyTests: XCTestCase {

    /// GDN, attention, GDN, attention: two segments with a full-attention
    /// tail and head between them, and a MoE mlp in every layer.
    private func tinyConfiguration(expertsPerToken: Int = 2) throws -> Qwen35TextConfiguration {
        let json = """
            {
                "model_type": "qwen3_5_moe",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 32,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 4,
                "vocab_size": 32,
                "full_attention_interval": 2,
                "num_experts": 8,
                "num_experts_per_tok": \(expertsPerToken),
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32
            }
            """
        return try JSONDecoder().decode(
            Qwen35TextConfiguration.self, from: Data(json.utf8))
    }

    private func assertBitIdentical(
        _ got: MLXArray, _ want: MLXArray, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(got.dtype, want.dtype, "\(label): dtype", file: file, line: line)
        XCTAssertEqual(got.shape, want.shape, "\(label): shape", file: file, line: line)
        guard got.shape == want.shape else { return }
        let a = got.asType(.float32).asArray(Float.self)
        let b = want.asType(.float32).asArray(Float.self)
        let mismatches = zip(a, b).lazy.filter { $0.bitPattern != $1.bitPattern }.count
        XCTAssertEqual(
            mismatches, 0, "\(label): \(mismatches)/\(a.count) elements differ bitwise",
            file: file, line: line)
    }

    private func assertCachesBitIdentical(
        _ got: [KVCache], _ want: [KVCache], _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        for (index, (g, w)) in zip(got, want).enumerated() {
            XCTAssertEqual(
                g.offset, w.offset, "\(label) cache \(index) offset", file: file, line: line)
            let gs = g.state
            let ws = w.state
            XCTAssertEqual(gs.count, ws.count, "\(label) cache \(index) state count")
            for (slot, (a, b)) in zip(gs, ws).enumerated() {
                assertBitIdentical(
                    a, b, "\(label) cache \(index) state \(slot)", file: file, line: line)
            }
        }
    }

    /// Prefill both cache sets identically, then run verification steps of
    /// `width` columns: one set through the compiled step
    /// (`applyFinalNorm: true`), the other through the general path
    /// (`applyFinalNorm: false`, then the same final norm).
    private func runSteps(
        dtype: DType, batch: Int, width: Int, checkpointAfter: Int?, seed: UInt64,
        quantized: Bool = false
    ) throws {
        let config = try tinyConfiguration()
        try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = Qwen35TextModel(config)
            model.update(parameters: model.parameters().mapValues { $0.asType(dtype) })
            if quantized {
                quantize(model: model, groupSize: 32, bits: 4)
            }
            eval(model)
            let inner = model.model

            let compiled = try model.newCache(parameters: nil)
            let general = try model.newCache(parameters: nil)
            let prompt = MLXRandom.randInt(0 ..< 32, [batch, 7]).asType(.int32)
            for cache in [compiled, general] {
                eval(inner.forward(prompt, cache: cache, applyFinalNorm: true))
            }
            assertCachesBitIdentical(compiled, general, "after prefill")

            for step in 0 ..< 3 {
                let tokens = MLXRandom.randInt(0 ..< 32, [batch, width]).asType(.int32)
                let label =
                    "\(dtype)\(quantized ? " q4" : "") B=\(batch) T=\(width) checkpoint=\(checkpointAfter.map(String.init) ?? "nil") step \(step)"

                let fast = inner.forward(
                    tokens, cache: compiled, applyFinalNorm: true,
                    checkpointAfter: checkpointAfter)
                let slow = inner.norm(
                    inner.forward(
                        tokens, cache: general, applyFinalNorm: false,
                        checkpointAfter: checkpointAfter))
                eval(fast, slow)

                assertBitIdentical(fast, slow, "\(label) hidden")
                assertCachesBitIdentical(compiled, general, label)

                if let split = checkpointAfter, split > 0, split < width {
                    if step % 2 == 1 {
                        // Reject the proposals: restore each GDN layer's
                        // checkpoint and trim the attention KV to match, so
                        // the next step continues from the restored state.
                        for cache in compiled + general {
                            if let mamba = cache as? MambaCache {
                                XCTAssertTrue(
                                    mamba.restoreSpeculativeCheckpoint(), "\(label) checkpoint")
                            } else {
                                XCTAssertEqual(cache.trim(width - split), width - split)
                            }
                        }
                        assertCachesBitIdentical(compiled, general, "\(label) restored checkpoint")
                    } else {
                        for cache in compiled + general {
                            (cache as? MambaCache)?.discardSpeculativeCheckpoint()
                        }
                    }
                }
            }
            XCTAssertGreaterThan(
                inner.compiledVerifySegmentCount, 0, "the compiled verify step never ran")
        }
    }

    func testCompiledVerifyMatchesGeneralPathBitwise() throws {
        for dtype in [DType.float16, DType.bfloat16] {
            try runSteps(dtype: dtype, batch: 1, width: 2, checkpointAfter: 1, seed: 21)
            try runSteps(dtype: dtype, batch: 2, width: 2, checkpointAfter: 1, seed: 22)
            try runSteps(dtype: dtype, batch: 1, width: 3, checkpointAfter: 2, seed: 23)
        }
        // Quantized weights, as served: the step's matmuls run the quantized
        // kernels inside the trace.
        try runSteps(
            dtype: .bfloat16, batch: 1, width: 2, checkpointAfter: 1, seed: 25, quantized: true)
        try runSteps(
            dtype: .bfloat16, batch: 2, width: 2, checkpointAfter: 1, seed: 26, quantized: true)
    }

    /// Uses all experts: rounding, which differs between step widths, could flip a choice.
    private func tinyModel(seed: UInt64) throws -> Qwen35TextModel {
        let config = try tinyConfiguration(expertsPerToken: 8)
        return withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = Qwen35TextModel(config)
            eval(model)
            return model
        }
    }

    /// Runs `tokens` through the compiled step or, without the final norm, the general path.
    private func step(
        _ tokens: [Int32], _ model: Qwen35TextModel, _ cache: [KVCache], compiled: Bool,
        checkpointAfter: Int? = nil
    ) {
        eval(
            model.model.forward(
                MLXArray(tokens).reshaped(1, -1), cache: cache, applyFinalNorm: compiled,
                checkpointAfter: checkpointAfter))
        eval(cache.flatMap(\.state))
    }

    private func worstDifference(_ a: [KVCache], _ b: [KVCache]) -> Float {
        zip(a, b).map { x, y in
            guard x.offset == y.offset, x.state.map(\.shape) == y.state.map(\.shape) else {
                return Float.infinity
            }
            return zip(x.state, y.state).map { abs($0 - $1).max().item(Float.self) }.max() ?? 0
        }.max() ?? 0
    }

    /// Taking back the last tokens of a step leaves the caches as if they had never been
    /// written, in one go and in two.
    func testUndoEqualsNeverHavingWrittenTheTokens() throws {
        let model = try tinyModel(seed: 31)
        let prompt = (0 ..< 7).map { Int32($0 * 5 % 32) }
        let tokens = (0 ..< 9).map { Int32($0 * 11 % 32) }
        func prefilled() throws -> [KVCache] {
            let cache = try model.newCache(parameters: nil)
            step(prompt, model, cache, compiled: false)
            return cache
        }
        let tolerance = MatmulPrecision.tolerance(float32: Float(1e-5), reduced: 5e-3)
        var closest = Float.infinity
        for compiled in [true, false] {
            for drafts in [1, 2, 3, 4, 8] {
                for undone in 1 ... drafts {
                    let label = "compiled \(compiled), \(undone) of \(drafts) taken back"
                    let expected = try prefilled()
                    step(
                        Array(tokens[...(drafts - undone)]), model, expected, compiled: compiled)
                    let kept = try prefilled()
                    for first in Set([undone, 1]) {
                        let cache = try prefilled()
                        step(
                            Array(tokens[...drafts]), model, cache, compiled: compiled,
                            checkpointAfter: 1)
                        XCTAssertEqual(rewindSpeculativePromptCache(cache, numTokens: first), first)
                        if undone > first {
                            XCTAssertEqual(
                                rewindSpeculativePromptCache(cache, numTokens: undone - first),
                                undone - first)
                        }
                        XCTAssertLessThan(worstDifference(cache, expected), tolerance, label)
                        XCTAssertEqual(
                            rewindSpeculativePromptCache(cache, numTokens: drafts - undone + 1), 0,
                            "\(label): the step's first token stays")
                    }
                    // One token more or less shows.
                    step(Array(tokens[..<(drafts - undone)]) + [31], model, kept, compiled: false)
                    closest = min(closest, worstDifference(kept, expected))
                }
            }
        }
        XCTAssertGreaterThan(closest, 10 * tolerance)
        XCTAssertGreaterThan(model.model.compiledVerifySegmentCount, 0)
    }

    /// A step's checkpoints replace those of the step before, whoever forgot to discard them.
    func testCheckpointsDoNotPileUp() throws {
        let model = try tinyModel(seed: 32)
        let cache = try model.newCache(parameters: nil)
        step([1, 2, 3], model, cache, compiled: false)
        let recurrent = cache.compactMap { $0 as? MambaCache }
        for compiled in [true, false] {
            for width in [5, 5, 3, 2, 9] {
                step(
                    Array(repeating: 4, count: width), model, cache, compiled: compiled,
                    checkpointAfter: 1)
                XCTAssertEqual(
                    recurrent.map(\.speculativeCheckpointCount), [width - 1, width - 1])
            }
        }
        // Qwen4 and the vision models save one.
        for _ in 0 ..< 2 {
            recurrent[0].saveSpeculativeCheckpoint(states: recurrent[0].state, advancedBy: 1)
            XCTAssertEqual(recurrent[0].speculativeCheckpointCount, 1)
        }
        discardSpeculativePromptCacheCheckpoints(cache)
        XCTAssertEqual(recurrent.map(\.speculativeCheckpointCount), [0, 0])
        XCTAssertEqual(rewindSpeculativePromptCache(cache, numTokens: 1), 0)
    }

    /// The model above, but able to take back `depth` tokens.
    private final class Rewinding: Module, LanguageModel, SpeculativeCacheRewindModel {
        let model: Qwen35TextModel
        let maximumNativeTargetCacheRewind: Int

        init(_ model: Qwen35TextModel, depth: Int) {
            self.model = model
            self.maximumNativeTargetCacheRewind = depth
            super.init()
        }

        func prepare(
            _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
        ) throws -> PrepareResult { .tokens(input.text) }

        func callAsFunction(
            _ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?
        ) -> LMOutput {
            model(input, cache: cache, state: state)
        }

        func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
            try model.newCache(parameters: parameters)
        }
    }

    /// A drafter that asks for everything gets what the target can take back. Its rounds end
    /// every way, and wherever the reply stops, the caches hold what was emitted.
    func testDraftCountIsClampedToTheRewindDepth() throws {
        let model = try tinyModel(seed: 33)
        XCTAssertEqual(model.maximumNativeTargetCacheRewind, 8)
        let prompt: [Int32] = [3, 1, 4, 1, 5]
        let parameters = GenerateParameters(maxTokens: 48, temperature: 0)
        var plain = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: parameters)
        var reply = [Int32]()
        while let token = plain.next() { reply.append(Int32(token)) }

        for depth in [1, 4, 8] {
            for stopAfter in [2, 3, 5, 6, 9, 20, 48] {
                // Wrong at every 7th place.
                let drafter = ChoosingDrafter(
                    promptLength: prompt.count, choose: { _, _ in .max },
                    draft: { $0 % 7 == 0 || $0 >= reply.count ? 0 : reply[$0] })
                var iterator = try MTPSpeculativeTokenIterator(
                    input: LMInput(tokens: MLXArray(prompt)),
                    mainModel: Rewinding(model, depth: depth), drafter: drafter,
                    parameters: parameters, blockSize: 2)
                let tokens = (0 ..< stopAfter).compactMap { _ in iterator.next().map(Int32.init) }
                iterator.finalizeGeneration()

                let label = "depth \(depth), stopped after \(stopAfter)"
                XCTAssertEqual(tokens, Array(reply.prefix(stopAfter)), label)
                XCTAssertNil(iterator.passthroughReason, label)
                XCTAssertEqual(drafter.asked.first?.maximum, depth, label)
                XCTAssertLessThanOrEqual(drafter.offered.max() ?? 0, depth, label)

                let written = iterator.mainCacheStorage.processedTokenCount - prompt.count
                XCTAssertTrue([stopAfter - 1, stopAfter].contains(written), "\(label): \(written)")
                let expected = try model.newCache(parameters: nil)
                step(prompt + reply.prefix(written), model, expected, compiled: false)
                eval(iterator.mainCache.flatMap(\.state))
                XCTAssertLessThan(
                    worstDifference(iterator.mainCache, expected),
                    MatmulPrecision.tolerance(float32: Float(1e-4), reduced: 2e-2), label)
            }
        }
    }
}
