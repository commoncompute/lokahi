import Foundation

public enum LokahiWireContractError: Error, Equatable {
    case invalidJSON(String)
    case duplicateKey(String)
    case messageTooLarge(String)
    case invalidKeys(String)
    case invalidValue(String)
    case streamViolation(String)
}

public enum LokahiWorkloadClassV1: String, Codable, Sendable {
    case interactive, throughput, background
}

public enum LokahiMessageRoleV1: String, Codable, Sendable {
    case system, user, assistant
}

public enum LokahiControlActionV1: String, Codable, Sendable {
    case cancel, drain
}

public enum LokahiEventKindV1: String, Codable, Sendable {
    case accepted, progress
    case textDelta = "text_delta"
    case queueState = "queue_state"
    case warning
}

public enum LokahiReceiptStatusV1: String, Codable, Sendable {
    case completed, failed, cancelled, rejected
}

public enum LokahiFinishReasonV1: String, Codable, Sendable {
    case stop, length, cancelled, error, rejected
}

public enum LokahiFailureStageV1: String, Codable, Sendable {
    case notStarted = "not_started"
    case running
    case partialOutput = "partial_output"
}

public enum LokahiBackendV1: String, Codable, Sendable {
    case mlx, metal, coreml, ane, cpu, hybrid
}

public enum LokahiRouteV1: String, Codable, Sendable {
    case batchGenerator = "batch_generator"
    case directSingleSequence = "direct_single_sequence"
    case nativePhaseProgram = "native_phase_program"
}

public struct LokahiModelV1: Codable, Equatable, Sendable {
    public let id: String
    public let revision: String
    public let artifactDigest: String
    public let adapterID: String
    public let quantization: String

    enum CodingKeys: String, CodingKey {
        case id, revision, quantization
        case artifactDigest = "artifact_digest"
        case adapterID = "adapter_id"
    }
}

public struct LokahiChatMessageV1: Codable, Equatable, Sendable {
    public let role: LokahiMessageRoleV1
    public let content: String
}

public struct LokahiSamplingV1: Codable, Equatable, Sendable {
    public let temperature: Double
    public let topP: Double
    public let seed: Int64?
    public let stop: [String]

    enum CodingKeys: String, CodingKey {
        case temperature, seed, stop
        case topP = "top_p"
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(temperature, forKey: .temperature)
        try container.encode(topP, forKey: .topP)
        if let seed {
            try container.encode(seed, forKey: .seed)
        } else {
            try container.encodeNil(forKey: .seed)
        }
        try container.encode(stop, forKey: .stop)
    }
}

public struct LokahiObjectiveV1: Codable, Equatable, Sendable {
    public let workloadClass: LokahiWorkloadClassV1
    public let contextTokens: Int
    public let maxOutputTokens: Int
    public let batchSize: Int
    public let targetTTFTMilliseconds: Double?
    public let minimumDecodeTokensPerSecond: Double?

    enum CodingKeys: String, CodingKey {
        case workloadClass = "workload_class"
        case contextTokens = "context_tokens"
        case maxOutputTokens = "max_output_tokens"
        case batchSize = "batch_size"
        case targetTTFTMilliseconds = "target_ttft_ms"
        case minimumDecodeTokensPerSecond = "min_decode_tokens_per_second"
    }
}

public struct LokahiMemoryPolicyV1: Codable, Equatable, Sendable {
    public let maxRuntimeMemoryBytes: Int64
    public let maxResidentWeightBytes: Int64?
    public let ssdOffload: String

    enum CodingKeys: String, CodingKey {
        case maxRuntimeMemoryBytes = "max_runtime_memory_bytes"
        case maxResidentWeightBytes = "max_resident_weight_bytes"
        case ssdOffload = "ssd_offload"
    }
}

public struct LokahiImageDescriptorV1: Codable, Equatable, Sendable {
    public let format: String
    public let width: Int64
    public let height: Int64
    public let byteLength: Int64

    enum CodingKeys: String, CodingKey {
        case format, width, height
        case byteLength = "byte_length"
    }
}

public struct LokahiStartRequestV1: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let messageType: String
    public let requestID: String
    public let taskID: String
    public let operation: String
    public let runtimeRevision: String
    public let createdAtUnixMilliseconds: Int64
    public let deadlineUnixMilliseconds: Int64
    public let model: LokahiModelV1
    public let messages: [LokahiChatMessageV1]
    public let sampling: LokahiSamplingV1
    public let objective: LokahiObjectiveV1
    public let memory: LokahiMemoryPolicyV1
    public let deploymentMode: String
    public var image: LokahiImageDescriptorV1? = nil
    public var cacheNamespace: String? = nil
    public var conversationID: String? = nil

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case messageType = "message_type"
        case requestID = "request_id"
        case taskID = "task_id"
        case operation
        case runtimeRevision = "runtime_revision"
        case createdAtUnixMilliseconds = "created_at_unix_ms"
        case deadlineUnixMilliseconds = "deadline_unix_ms"
        case model, messages, sampling, objective, memory, image
        case deploymentMode = "deployment_mode"
        case cacheNamespace = "cache_namespace"
        case conversationID = "conversation_id"
    }
}

public struct LokahiControlV1: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let messageType: String
    public let controlID: String
    public let action: LokahiControlActionV1
    public let targetRequestID: String?
    public let issuedAtUnixMilliseconds: Int64

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case messageType = "message_type"
        case controlID = "control_id"
        case action
        case targetRequestID = "target_request_id"
        case issuedAtUnixMilliseconds = "issued_at_unix_ms"
    }
}

public struct LokahiEventV1: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let messageType: String
    public let requestID: String
    public let sequence: Int64
    public let kind: LokahiEventKindV1
    public let emittedAtUnixMilliseconds: Int64
    public let progress: Double?
    public let textDelta: String?
    public let generatedTokensDelta: Int?
    public let queuePosition: Int?
    public let queueDepth: Int?
    public let message: String?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case messageType = "message_type"
        case requestID = "request_id"
        case sequence, kind
        case emittedAtUnixMilliseconds = "emitted_at_unix_ms"
        case progress
        case textDelta = "text_delta"
        case generatedTokensDelta = "generated_tokens_delta"
        case queuePosition = "queue_position"
        case queueDepth = "queue_depth"
        case message
    }
}

public struct LokahiUsageV1: Codable, Equatable, Sendable {
    public let promptTokens: Int
    public let completionTokens: Int
    public let totalTokens: Int

    enum CodingKeys: String, CodingKey {
        case promptTokens = "prompt_tokens"
        case completionTokens = "completion_tokens"
        case totalTokens = "total_tokens"
    }
}

public struct LokahiMetricsV1: Codable, Equatable, Sendable {
    public let queueMilliseconds: Double
    public let ttftMilliseconds: Double?
    public let interTokenLatencyMilliseconds: Double?
    public let decodeTokensPerSecond: Double?
    public let peakMemoryBytes: Int64
    public let maximumBatchSize: Int

    enum CodingKeys: String, CodingKey {
        case queueMilliseconds = "queue_ms"
        case ttftMilliseconds = "ttft_ms"
        case interTokenLatencyMilliseconds = "inter_token_latency_ms"
        case decodeTokensPerSecond = "decode_tokens_per_second"
        case peakMemoryBytes = "peak_memory_bytes"
        case maximumBatchSize = "maximum_batch_size"
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(queueMilliseconds, forKey: .queueMilliseconds)
        if let ttftMilliseconds {
            try container.encode(ttftMilliseconds, forKey: .ttftMilliseconds)
        } else {
            try container.encodeNil(forKey: .ttftMilliseconds)
        }
        if let interTokenLatencyMilliseconds {
            try container.encode(interTokenLatencyMilliseconds, forKey: .interTokenLatencyMilliseconds)
        } else {
            try container.encodeNil(forKey: .interTokenLatencyMilliseconds)
        }
        if let decodeTokensPerSecond {
            try container.encode(decodeTokensPerSecond, forKey: .decodeTokensPerSecond)
        } else {
            try container.encodeNil(forKey: .decodeTokensPerSecond)
        }
        try container.encode(peakMemoryBytes, forKey: .peakMemoryBytes)
        try container.encode(maximumBatchSize, forKey: .maximumBatchSize)
    }
}

public struct LokahiExecutionV1: Codable, Equatable, Sendable {
    public let backend: LokahiBackendV1
    public let route: LokahiRouteV1
    public let planID: String
    public let evidenceIDs: [String]
    public let fallbackUsed: Bool
    public let fallbackReason: String?

    enum CodingKeys: String, CodingKey {
        case backend, route
        case planID = "plan_id"
        case evidenceIDs = "evidence_ids"
        case fallbackUsed = "fallback_used"
        case fallbackReason = "fallback_reason"
    }
}

public struct LokahiFailureV1: Codable, Equatable, Sendable {
    public let code: String
    public let stage: LokahiFailureStageV1
    public let retryable: Bool
    public let message: String
}

public struct LokahiReceiptV1: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let messageType: String
    public let requestID: String
    public let terminalSequence: Int64
    public let status: LokahiReceiptStatusV1
    public let finishReason: LokahiFinishReasonV1
    public let completedAtUnixMilliseconds: Int64
    public let outputText: String?
    public let usage: LokahiUsageV1
    public let metrics: LokahiMetricsV1
    public let execution: LokahiExecutionV1
    public let failure: LokahiFailureV1?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case messageType = "message_type"
        case requestID = "request_id"
        case terminalSequence = "terminal_sequence"
        case status
        case finishReason = "finish_reason"
        case completedAtUnixMilliseconds = "completed_at_unix_ms"
        case outputText = "output_text"
        case usage, metrics, execution, failure
    }
}

public enum LokahiEnvelopeV1: Equatable, Sendable {
    case start(LokahiStartRequestV1)
    case control(LokahiControlV1)
    case event(LokahiEventV1)
    case receipt(LokahiReceiptV1)
}

public enum LokahiWireDecoderV1 {
    public static let startMaximumBytes = 1_048_576
    public static let controlMaximumBytes = 16_384
    public static let eventMaximumBytes = 131_072
    public static let receiptMaximumBytes = 2_097_152

    private static let decoder = JSONDecoder()

    public static func decodeEnvelope(_ data: Data) throws -> LokahiEnvelopeV1 {
        try JSONDuplicateKeyScanner.scan(data)
        let object = try jsonObject(data)
        guard let type = object["message_type"] as? String else {
            throw LokahiWireContractError.invalidValue("message_type")
        }
        switch type {
        case "start": return .start(try decodeStart(data, preflighted: true))
        case "control": return .control(try decodeControl(data, preflighted: true))
        case "event": return .event(try decodeEvent(data, preflighted: true))
        case "receipt": return .receipt(try decodeReceipt(data, preflighted: true))
        default: throw LokahiWireContractError.invalidValue("message_type")
        }
    }

    public static func decodeStart(_ data: Data) throws -> LokahiStartRequestV1 {
        try decodeStart(data, preflighted: false)
    }

    public static func decodeControl(_ data: Data) throws -> LokahiControlV1 {
        try decodeControl(data, preflighted: false)
    }

    public static func decodeEvent(_ data: Data) throws -> LokahiEventV1 {
        try decodeEvent(data, preflighted: false)
    }

    public static func decodeReceipt(_ data: Data) throws -> LokahiReceiptV1 {
        try decodeReceipt(data, preflighted: false)
    }

    public static func encode<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(value)
    }

    private static func decodeStart(_ data: Data, preflighted: Bool) throws -> LokahiStartRequestV1 {
        if !preflighted { try JSONDuplicateKeyScanner.scan(data) }
        try maximum(data, startMaximumBytes, "start")
        let object = try jsonObject(data)
        try exact(object, "start", required: [
            "schema_version", "message_type", "request_id", "task_id", "operation",
            "runtime_revision", "created_at_unix_ms", "deadline_unix_ms", "model",
            "messages", "sampling", "objective", "memory", "deployment_mode",
        ], optional: ["image", "cache_namespace", "conversation_id"])
        if object["image"] != nil {
            try exact(try child(object, "image"), "image", required: ["format", "width", "height", "byte_length"])
        }
        try exact(try child(object, "model"), "model", required: [
            "id", "revision", "artifact_digest", "adapter_id", "quantization",
        ])
        guard let messages = object["messages"] as? [[String: Any]] else {
            throw LokahiWireContractError.invalidValue("messages")
        }
        for (index, message) in messages.enumerated() {
            try exact(message, "messages[\(index)]", required: ["role", "content"])
        }
        try exact(try child(object, "sampling"), "sampling", required: ["temperature", "top_p", "seed", "stop"])
        try exact(
            try child(object, "objective"), "objective",
            required: ["workload_class", "context_tokens", "max_output_tokens", "batch_size"],
            optional: ["target_ttft_ms", "min_decode_tokens_per_second"]
        )
        try exact(
            try child(object, "memory"), "memory",
            required: ["max_runtime_memory_bytes", "ssd_offload"],
            optional: ["max_resident_weight_bytes"]
        )
        let request = try decoder.decode(LokahiStartRequestV1.self, from: data)
        try validate(request)
        return request
    }

    private static func decodeControl(_ data: Data, preflighted: Bool) throws -> LokahiControlV1 {
        if !preflighted { try JSONDuplicateKeyScanner.scan(data) }
        try maximum(data, controlMaximumBytes, "control")
        let object = try jsonObject(data)
        try exact(
            object, "control",
            required: ["schema_version", "message_type", "control_id", "action", "issued_at_unix_ms"],
            optional: ["target_request_id"]
        )
        let control = try decoder.decode(LokahiControlV1.self, from: data)
        try validate(control)
        return control
    }

    private static func decodeEvent(_ data: Data, preflighted: Bool) throws -> LokahiEventV1 {
        if !preflighted { try JSONDuplicateKeyScanner.scan(data) }
        try maximum(data, eventMaximumBytes, "event")
        let object = try jsonObject(data)
        try exact(
            object, "event",
            required: ["schema_version", "message_type", "request_id", "sequence", "kind", "emitted_at_unix_ms"],
            optional: ["progress", "text_delta", "generated_tokens_delta", "queue_position", "queue_depth", "message"]
        )
        let event = try decoder.decode(LokahiEventV1.self, from: data)
        try validate(event)
        return event
    }

    private static func decodeReceipt(_ data: Data, preflighted: Bool) throws -> LokahiReceiptV1 {
        if !preflighted { try JSONDuplicateKeyScanner.scan(data) }
        try maximum(data, receiptMaximumBytes, "receipt")
        let object = try jsonObject(data)
        try exact(
            object, "receipt",
            required: [
                "schema_version", "message_type", "request_id", "terminal_sequence",
                "status", "finish_reason", "completed_at_unix_ms", "usage", "metrics", "execution",
            ],
            optional: ["output_text", "failure"]
        )
        try exact(try child(object, "usage"), "usage", required: ["prompt_tokens", "completion_tokens", "total_tokens"])
        try exact(try child(object, "metrics"), "metrics", required: [
            "queue_ms", "ttft_ms", "inter_token_latency_ms", "decode_tokens_per_second", "peak_memory_bytes", "maximum_batch_size",
        ])
        try exact(
            try child(object, "execution"), "execution",
            required: ["backend", "route", "plan_id", "evidence_ids", "fallback_used"],
            optional: ["fallback_reason"]
        )
        if object["failure"] != nil {
            try exact(try child(object, "failure"), "failure", required: ["code", "stage", "retryable", "message"])
        }
        let receipt = try decoder.decode(LokahiReceiptV1.self, from: data)
        try validate(receipt)
        return receipt
    }

    private static func validate(_ request: LokahiStartRequestV1) throws {
        guard request.schemaVersion == 1, request.messageType == "start",
              validIdentifier(request.requestID), validIdentifier(request.taskID),
              ["llm.generate", "vlm.generate"].contains(request.operation),
              request.runtimeRevision.matches("^[0-9a-f]{64}$"),
              request.createdAtUnixMilliseconds >= 0,
              request.deadlineUnixMilliseconds > request.createdAtUnixMilliseconds,
              request.deadlineUnixMilliseconds - request.createdAtUnixMilliseconds <= 86_400_000,
              request.deploymentMode == "supported",
              request.cacheNamespace.map(validIdentifier) ?? true,
              request.conversationID.map(validIdentifier) ?? true else {
            throw LokahiWireContractError.invalidValue("start envelope")
        }
        if request.operation == "vlm.generate" {
            let maximum: Int64 = 16 * 1024 * 1024
            guard request.messages.count == 1, request.messages.first?.role.rawValue == "user",
                  let image = request.image, image.format == "rgb8",
                  (1...(maximum / 3)).contains(image.width), (1...(maximum / 3)).contains(image.height),
                  (3...maximum).contains(image.byteLength), image.byteLength == image.width * image.height * 3 else {
                throw LokahiWireContractError.invalidValue("image")
            }
        } else if request.image != nil {
            throw LokahiWireContractError.invalidValue("image for text operation")
        }
        guard validIdentifier(request.model.id),
              request.model.revision.matches("^(?:[0-9a-f]{40}|[0-9a-f]{64})$"),
              request.model.artifactDigest.matches("^sha256:[0-9a-f]{64}$"),
              request.model.adapterID.matches("^[a-z0-9][a-z0-9._-]{0,63}$"),
              (1...64).contains(request.model.quantization.count) else {
            throw LokahiWireContractError.invalidValue("model")
        }
        guard (1...128).contains(request.messages.count),
              request.messages.allSatisfy({ (1...65_536).contains($0.content.count) }),
              request.messages.reduce(0, { $0 + $1.content.count }) <= 524_288,
              request.sampling.temperature.isFinite,
              (0...2).contains(request.sampling.temperature),
              request.sampling.topP.isFinite,
              request.sampling.topP > 0, request.sampling.topP <= 1,
              request.sampling.stop.count <= 4,
              Set(request.sampling.stop).count == request.sampling.stop.count,
              request.sampling.stop.allSatisfy({ (1...128).contains($0.count) }) else {
            throw LokahiWireContractError.invalidValue("messages or sampling")
        }
        guard (1...131_072).contains(request.objective.contextTokens),
              (1...8_192).contains(request.objective.maxOutputTokens),
              request.objective.batchSize == 1,
              positiveFinite(request.objective.targetTTFTMilliseconds),
              positiveFinite(request.objective.minimumDecodeTokensPerSecond),
              request.memory.maxRuntimeMemoryBytes >= 268_435_456,
              request.memory.maxResidentWeightBytes.map({ $0 > 0 && $0 <= request.memory.maxRuntimeMemoryBytes }) ?? true,
              request.memory.ssdOffload == "disabled" else {
            throw LokahiWireContractError.invalidValue("objective or memory")
        }
    }

    private static func validate(_ control: LokahiControlV1) throws {
        guard control.schemaVersion == 1, control.messageType == "control",
              validIdentifier(control.controlID), control.issuedAtUnixMilliseconds >= 0 else {
            throw LokahiWireContractError.invalidValue("control envelope")
        }
        switch control.action {
        case .cancel:
            guard let target = control.targetRequestID, validIdentifier(target) else {
                throw LokahiWireContractError.invalidValue("cancel target")
            }
        case .drain:
            guard control.targetRequestID == nil else {
                throw LokahiWireContractError.invalidValue("drain target")
            }
        }
    }

    private static func validate(_ event: LokahiEventV1) throws {
        guard event.schemaVersion == 1, event.messageType == "event",
              validIdentifier(event.requestID), event.sequence >= 0,
              event.emittedAtUnixMilliseconds >= 0 else {
            throw LokahiWireContractError.invalidValue("event envelope")
        }
        let fields = [
            event.progress != nil, event.textDelta != nil, event.generatedTokensDelta != nil,
            event.queuePosition != nil, event.queueDepth != nil, event.message != nil,
        ]
        switch event.kind {
        case .accepted:
            guard fields[0...4].allSatisfy({ !$0 }) else { throw LokahiWireContractError.invalidValue("accepted fields") }
        case .progress:
            guard let progress = event.progress, progress.isFinite, (0...1).contains(progress),
                  event.textDelta == nil, event.generatedTokensDelta == nil,
                  event.queuePosition == nil, event.queueDepth == nil else {
                throw LokahiWireContractError.invalidValue("progress fields")
            }
        case .textDelta:
            guard let text = event.textDelta, (1...65_536).contains(text.count),
                  let tokens = event.generatedTokensDelta, (0...8_192).contains(tokens),
                  event.progress == nil, event.queuePosition == nil,
                  event.queueDepth == nil, event.message == nil else {
                throw LokahiWireContractError.invalidValue("text delta fields")
            }
        case .queueState:
            guard let position = event.queuePosition, position >= 0,
                  let depth = event.queueDepth, depth >= 0,
                  event.progress == nil, event.textDelta == nil,
                  event.generatedTokensDelta == nil else {
                throw LokahiWireContractError.invalidValue("queue fields")
            }
        case .warning:
            guard let message = event.message, (1...1_024).contains(message.count),
                  fields[0...4].allSatisfy({ !$0 }) else {
                throw LokahiWireContractError.invalidValue("warning fields")
            }
        }
        if let message = event.message, !(1...1_024).contains(message.count) {
            throw LokahiWireContractError.invalidValue("event message")
        }
    }

    private static func validate(_ receipt: LokahiReceiptV1) throws {
        guard receipt.schemaVersion == 1, receipt.messageType == "receipt",
              validIdentifier(receipt.requestID), receipt.terminalSequence >= 0,
              receipt.completedAtUnixMilliseconds >= 0,
              receipt.usage.promptTokens >= 0, receipt.usage.completionTokens >= 0,
              receipt.usage.totalTokens == receipt.usage.promptTokens + receipt.usage.completionTokens,
              receipt.metrics.queueMilliseconds.isFinite, receipt.metrics.queueMilliseconds >= 0,
              optionalNonNegativeFinite(receipt.metrics.ttftMilliseconds),
              optionalNonNegativeFinite(receipt.metrics.interTokenLatencyMilliseconds),
              positiveFinite(receipt.metrics.decodeTokensPerSecond),
              receipt.metrics.peakMemoryBytes >= 0, receipt.metrics.maximumBatchSize >= 1,
              validIdentifier(receipt.execution.planID), receipt.execution.evidenceIDs.count <= 16,
              Set(receipt.execution.evidenceIDs).count == receipt.execution.evidenceIDs.count,
              receipt.execution.evidenceIDs.allSatisfy(validIdentifier) else {
            throw LokahiWireContractError.invalidValue("receipt fields")
        }
        if receipt.execution.fallbackUsed {
            guard let reason = receipt.execution.fallbackReason, (1...512).contains(reason.count) else {
                throw LokahiWireContractError.invalidValue("fallback reason")
            }
        } else if receipt.execution.fallbackReason != nil {
            throw LokahiWireContractError.invalidValue("unexpected fallback reason")
        }
        switch (receipt.status, receipt.finishReason) {
        case (.completed, .stop), (.completed, .length):
            guard receipt.outputText != nil, receipt.failure == nil else {
                throw LokahiWireContractError.invalidValue("completed receipt")
            }
        case (.failed, .error), (.cancelled, .cancelled), (.rejected, .rejected):
            guard let failure = receipt.failure, validIdentifier(failure.code),
                  (1...1_024).contains(failure.message.count) else {
                throw LokahiWireContractError.invalidValue("failure receipt")
            }
            if receipt.status == .rejected && failure.stage != .notStarted {
                throw LokahiWireContractError.invalidValue("rejected failure stage")
            }
        default:
            throw LokahiWireContractError.invalidValue("status and finish reason")
        }
        if let output = receipt.outputText, output.count > 1_048_576 {
            throw LokahiWireContractError.invalidValue("output_text")
        }
    }

    private static func maximum(_ data: Data, _ maximum: Int, _ name: String) throws {
        if data.count > maximum { throw LokahiWireContractError.messageTooLarge(name) }
    }

    private static func jsonObject(_ data: Data) throws -> [String: Any] {
        do {
            guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw LokahiWireContractError.invalidJSON("top-level value is not an object")
            }
            return object
        } catch let error as LokahiWireContractError {
            throw error
        } catch {
            throw LokahiWireContractError.invalidJSON(error.localizedDescription)
        }
    }

    private static func child(_ object: [String: Any], _ key: String) throws -> [String: Any] {
        guard let value = object[key] as? [String: Any] else {
            throw LokahiWireContractError.invalidValue(key)
        }
        return value
    }

    private static func exact(
        _ object: [String: Any], _ name: String,
        required: Set<String>, optional: Set<String> = []
    ) throws {
        let keys = Set(object.keys)
        let missing = required.subtracting(keys)
        let unknown = keys.subtracting(required.union(optional))
        if !missing.isEmpty || !unknown.isEmpty {
            throw LokahiWireContractError.invalidKeys("\(name): missing=\(missing.sorted()), unknown=\(unknown.sorted())")
        }
    }

    private static func validIdentifier(_ value: String) -> Bool {
        value.matches("^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
    }

    private static func positiveFinite(_ value: Double?) -> Bool {
        value.map({ $0.isFinite && $0 > 0 }) ?? true
    }

    private static func optionalNonNegativeFinite(_ value: Double?) -> Bool {
        value.map({ $0.isFinite && $0 >= 0 }) ?? true
    }
}

public struct LokahiStreamStateV1: Sendable {
    public let requestID: String
    public private(set) var lastSequence: Int64?
    public private(set) var isTerminal = false

    public init(requestID: String) {
        self.requestID = requestID
    }

    public mutating func accept(_ event: LokahiEventV1) throws {
        guard !isTerminal, event.requestID == requestID else {
            throw LokahiWireContractError.streamViolation("event after terminal or wrong request")
        }
        if let lastSequence {
            guard event.sequence > lastSequence else {
                throw LokahiWireContractError.streamViolation("event sequence is not monotonic")
            }
        } else if event.sequence != 0 || event.kind != .accepted {
            throw LokahiWireContractError.streamViolation("first event must be accepted sequence 0")
        }
        lastSequence = event.sequence
    }

    public mutating func accept(_ receipt: LokahiReceiptV1) throws {
        guard !isTerminal, receipt.requestID == requestID else {
            throw LokahiWireContractError.streamViolation("duplicate terminal or wrong request")
        }
        if let lastSequence, receipt.terminalSequence <= lastSequence {
            throw LokahiWireContractError.streamViolation("terminal sequence is not monotonic")
        }
        lastSequence = receipt.terminalSequence
        isTerminal = true
    }
}

private extension String {
    func matches(_ pattern: String) -> Bool {
        range(of: pattern, options: .regularExpression) != nil
    }
}

private enum JSONDuplicateKeyScanner {
    static func scan(_ data: Data) throws {
        var parser = Parser(bytes: Array(data))
        try parser.parseValue()
        parser.skipWhitespace()
        guard parser.index == parser.bytes.count else {
            throw LokahiWireContractError.invalidJSON("trailing bytes")
        }
    }

    private struct Parser {
        let bytes: [UInt8]
        var index = 0

        mutating func skipWhitespace() {
            while index < bytes.count && [9, 10, 13, 32].contains(bytes[index]) { index += 1 }
        }

        mutating func parseValue() throws {
            skipWhitespace()
            guard index < bytes.count else { throw invalid("unexpected end") }
            switch bytes[index] {
            case 123: try parseObject()
            case 91: try parseArray()
            case 34: _ = try parseString()
            default: try parsePrimitive()
            }
        }

        mutating func parseObject() throws {
            index += 1
            skipWhitespace()
            var keys = Set<String>()
            if consume(125) { return }
            while true {
                skipWhitespace()
                let key = try parseString()
                if !keys.insert(key).inserted { throw LokahiWireContractError.duplicateKey(key) }
                skipWhitespace()
                guard consume(58) else { throw invalid("missing object colon") }
                try parseValue()
                skipWhitespace()
                if consume(125) { return }
                guard consume(44) else { throw invalid("missing object comma") }
            }
        }

        mutating func parseArray() throws {
            index += 1
            skipWhitespace()
            if consume(93) { return }
            while true {
                try parseValue()
                skipWhitespace()
                if consume(93) { return }
                guard consume(44) else { throw invalid("missing array comma") }
            }
        }

        mutating func parseString() throws -> String {
            guard consume(34) else { throw invalid("expected string") }
            let start = index - 1
            var escaped = false
            while index < bytes.count {
                let byte = bytes[index]
                index += 1
                if escaped { escaped = false; continue }
                if byte == 92 { escaped = true; continue }
                if byte == 34 {
                    let encoded = Data(bytes[start..<index])
                    do { return try JSONDecoder().decode(String.self, from: encoded) }
                    catch { throw invalid("invalid string") }
                }
            }
            throw invalid("unterminated string")
        }

        mutating func parsePrimitive() throws {
            let start = index
            while index < bytes.count && ![9, 10, 13, 32, 44, 93, 125].contains(bytes[index]) {
                index += 1
            }
            guard index > start else { throw invalid("invalid primitive") }
        }

        mutating func consume(_ byte: UInt8) -> Bool {
            guard index < bytes.count, bytes[index] == byte else { return false }
            index += 1
            return true
        }

        func invalid(_ message: String) -> LokahiWireContractError {
            .invalidJSON(message)
        }
    }
}
