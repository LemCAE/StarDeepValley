using System.Text.Json;
using System.Text.Json.Serialization;

namespace StarDeepBridge;

public static class ProtocolConstants
{
    public const string Version = "0.1.0";
}

public sealed class ProtocolRequest
{
    [JsonPropertyName("protocol_version")]
    public string ProtocolVersion { get; set; } = ProtocolConstants.Version;

    [JsonPropertyName("request_id")]
    public string RequestId { get; set; } = "";

    [JsonPropertyName("type")]
    public string Type { get; set; } = "";

    [JsonPropertyName("timestamp")]
    public double Timestamp { get; set; }

    [JsonPropertyName("payload")]
    public JsonElement Payload { get; set; }
}

public sealed class ProtocolResponse
{
    [JsonPropertyName("protocol_version")]
    public string ProtocolVersion { get; set; } = ProtocolConstants.Version;

    [JsonPropertyName("request_id")]
    public string RequestId { get; set; } = "";

    [JsonPropertyName("ok")]
    public bool Ok { get; set; } = true;

    [JsonPropertyName("error_code")]
    public string? ErrorCode { get; set; }

    [JsonPropertyName("error_message")]
    public string? ErrorMessage { get; set; }

    [JsonPropertyName("timestamp")]
    public double Timestamp { get; set; } = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;

    [JsonPropertyName("payload")]
    public object Payload { get; set; } = new Dictionary<string, object?>();

    [JsonPropertyName("events")]
    public List<GameEventMessage> Events { get; set; } = new();
}

public sealed class GameEventMessage
{
    [JsonPropertyName("schema_version")]
    public string SchemaVersion { get; set; } = ProtocolConstants.Version;

    [JsonPropertyName("event_id")]
    public string EventId { get; set; } = Guid.NewGuid().ToString("N")[..10];

    [JsonPropertyName("seq")]
    public long Seq { get; set; }

    [JsonPropertyName("event_type")]
    public string EventType { get; set; } = "";

    [JsonPropertyName("tick")]
    public long Tick { get; set; }

    [JsonPropertyName("timestamp")]
    public double Timestamp { get; set; } = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;

    [JsonPropertyName("payload")]
    public object Payload { get; set; } = new Dictionary<string, object?>();
}
