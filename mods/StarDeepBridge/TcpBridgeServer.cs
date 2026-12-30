using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using StardewModdingAPI;

namespace StarDeepBridge;

/// <summary>
/// Thread-safe local TCP/NDJSON server. Incoming requests are marshalled onto the main game thread.
/// </summary>
public sealed class TcpBridgeServer : IDisposable
{
    private readonly BridgeConfig _config;
    private readonly IMonitor _monitor;
    private readonly Func<ProtocolRequest, ProtocolResponse> _handler;

    private TcpListener? _listener;
    private CancellationTokenSource? _cts;
    private Task? _acceptTask;
    private readonly ConcurrentQueue<PendingCommand> _mainThreadQueue = new();
    private readonly ConcurrentQueue<GameEventMessage> _eventQueue = new();
    private long _eventSeq = 0;
    private long _requestsProcessed = 0;

    public TcpBridgeServer(BridgeConfig config, IMonitor monitor, Func<ProtocolRequest, ProtocolResponse> handler)
    {
        _config = config;
        _monitor = monitor;
        _handler = handler;
    }

    public int ConnectedClients { get; private set; }
    public long RequestsProcessed => _requestsProcessed;
    public long EventSeq => Interlocked.Read(ref _eventSeq);

    public void Start()
    {
        _cts = new CancellationTokenSource();
        var ip = IPAddress.TryParse(_config.Host, out var parsed) ? parsed : IPAddress.Loopback;
        _listener = new TcpListener(ip, _config.Port);
        _listener.Start();
        _acceptTask = Task.Run(() => AcceptLoopAsync(_cts.Token));
        _monitor.Log($"StarDeepBridge listening on tcp://{ip}:{_config.Port} (protocol {ProtocolConstants.Version}).", LogLevel.Info);
    }

    public void EnqueueEvent(string eventType, long tick, object? payload = null)
    {
        // Bound buffer size so disconnected sessions never leak memory
        while (_eventQueue.Count > 512)
            _eventQueue.TryDequeue(out _);

        _eventQueue.Enqueue(new GameEventMessage
        {
            Seq = Interlocked.Increment(ref _eventSeq),
            EventType = eventType,
            Tick = tick,
            Payload = payload ?? new Dictionary<string, object?>(),
        });
    }

    public List<GameEventMessage> DrainEvents()
    {
        var list = new List<GameEventMessage>();
        while (_eventQueue.TryDequeue(out var ev))
            list.Add(ev);
        return list;
    }

    public void DrainMainThreadQueue(int maxPerTick = 32)
    {
        int processed = 0;
        while (processed < maxPerTick && _mainThreadQueue.TryDequeue(out var cmd))
        {
            processed++;
            try
            {
                var resp = _handler(cmd.Request);
                resp.Events.AddRange(DrainEvents());
                cmd.Completion.TrySetResult(resp);
                Interlocked.Increment(ref _requestsProcessed);
            }
            catch (Exception ex)
            {
                cmd.Completion.TrySetResult(new ProtocolResponse
                {
                    RequestId = cmd.Request.RequestId,
                    Ok = false,
                    ErrorCode = "HANDLER_EXCEPTION",
                    ErrorMessage = ex.Message,
                });
            }
        }
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested && _listener != null)
        {
            try
            {
                TcpClient client = await _listener.AcceptTcpClientAsync(ct);
                _ = Task.Run(() => HandleClientAsync(client, ct), ct);
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch (Exception ex)
            {
                _monitor.Log($"TCP accept error: {ex.Message}", LogLevel.Warn);
            }
        }
    }

    private async Task HandleClientAsync(TcpClient client, CancellationToken ct)
    {
        ConnectedClients++;
        try
        {
            using (client)
            using (var stream = client.GetStream())
            using (var reader = new StreamReader(stream, Encoding.UTF8))
            using (var writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true })
            {
                while (!ct.IsCancellationRequested && client.Connected)
                {
                    string? line = await reader.ReadLineAsync();
                    if (line == null) break;
                    if (string.IsNullOrWhiteSpace(line)) continue;

                    ProtocolRequest? req;
                    try
                    {
                        req = JsonSerializer.Deserialize<ProtocolRequest>(line);
                        if (req == null) continue;
                    }
                    catch (Exception ex)
                    {
                        var bad = new ProtocolResponse
                        {
                            Ok = false,
                            ErrorCode = "INVALID_JSON",
                            ErrorMessage = ex.Message,
                        };
                        await writer.WriteLineAsync(JsonSerializer.Serialize(bad));
                        continue;
                    }

                    // Heartbeat responds immediately on IO thread without blocking on game pause.
                    ProtocolResponse resp;
                    if (string.Equals(req.Type, "heartbeat", StringComparison.OrdinalIgnoreCase))
                    {
                        resp = new ProtocolResponse
                        {
                            RequestId = req.RequestId,
                            Ok = true,
                            Payload = new Dictionary<string, object?> { ["status"] = "alive" },
                        };
                    }
                    else
                    {
                        var tcs = new TaskCompletionSource<ProtocolResponse>(TaskCreationOptions.RunContinuationsAsynchronously);
                        _mainThreadQueue.Enqueue(new PendingCommand(req, tcs));
                        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                        timeoutCts.CancelAfter(TimeSpan.FromSeconds(15));
                        try
                        {
                            resp = await tcs.Task.WaitAsync(timeoutCts.Token);
                        }
                        catch (OperationCanceledException)
                        {
                            resp = new ProtocolResponse
                            {
                                RequestId = req.RequestId,
                                Ok = false,
                                ErrorCode = "MAIN_THREAD_TIMEOUT",
                                ErrorMessage = "Game thread did not process request in time.",
                            };
                        }
                    }

                    await writer.WriteLineAsync(JsonSerializer.Serialize(resp));
                }
            }
        }
        catch (Exception ex)
        {
            _monitor.Log($"TCP client session ended: {ex.Message}", LogLevel.Trace);
        }
        finally
        {
            ConnectedClients = Math.Max(0, ConnectedClients - 1);
        }
    }

    public void Dispose()
    {
        try
        {
            _cts?.Cancel();
            _listener?.Stop();
        }
        catch
        {
            // ignore shutdown errors
        }
        _cts?.Dispose();
    }

    private sealed record PendingCommand(ProtocolRequest Request, TaskCompletionSource<ProtocolResponse> Completion);
}
