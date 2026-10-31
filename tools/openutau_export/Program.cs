// Render .ustx projects to .wav with OpenUtau's engine, without its GUI.
//
//   openutau_export <OpenUtau dir> <project.ustx> <out.wav> [--singer ID] [--pitch-model]
//                   [--save-ustx tuned.ustx] [--save-only] [--phonemes-json PATH] [--gpu]
//
// The OpenUtau dir is a portable install (Singers/, Dependencies/, OpenUtau.Core.dll);
// its assemblies and native libraries are loaded from there. ONNX inference runs on the
// CPU unless --gpu is given (the GPU is shared with training jobs). --singer overrides
// the singer of every track. --pitch-model first runs the voicebank's pitch model over every
// note ("Load rendered pitch", Ctrl+R in the piano roll) and sings its curve instead of the
// flat note pitch; --save-ustx writes that tuned project (--save-only: and stops there,
// writing no .wav); --phonemes-json writes where each phoneme was placed (ticks).
// Preferences are not saved.
using System.Collections.Concurrent;
using OpenUtau.Core;
using System.Reflection;
using System.Runtime.Loader;

static class Program {
    static string ouDir;

    static int Main(string[] args) {
        if (args.Length < 3) {
            Console.Error.WriteLine("usage: openutau_export <OpenUtau dir> <project.ustx> <out.wav> [--singer ID] [--pitch-model] [--save-ustx PATH] [--save-only] [--phonemes-json PATH] [--gpu]");
            return 2;
        }
        ouDir = Path.GetFullPath(args[0]);
        Environment.SetEnvironmentVariable("PATH", ouDir + ";" + Environment.GetEnvironmentVariable("PATH"));
        AssemblyLoadContext.Default.Resolving += (ctx, name) => {
            var dll = Path.Combine(ouDir, name.Name + ".dll");
            return File.Exists(dll) ? ctx.LoadFromAssemblyPath(dll) : null;
        };
        return Exporter.Run(ouDir, Path.GetFullPath(args[1]), Path.GetFullPath(args[2]),
            OptionValue(args, "--singer"), args.Contains("--pitch-model"), OptionValue(args, "--save-ustx"),
            args.Contains("--save-only"), args.Contains("--gpu"), OptionValue(args, "--phonemes-json"));
    }

    static string OptionValue(string[] args, string name) {
        int i = Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }
}

// A separate class so OpenUtau types are only touched after the resolver is installed.
static class Exporter {
    // The "UI thread": OpenUtau posts phonemizer results and commands here.
    static readonly BlockingCollection<Action> queue = new();

    sealed class QueueScheduler : TaskScheduler {
        protected override void QueueTask(Task task) => queue.Add(() => TryExecuteTask(task));
        protected override bool TryExecuteTaskInline(Task task, bool wasQueued) => false;
        protected override IEnumerable<Task> GetScheduledTasks() => Array.Empty<Task>();
    }

    sealed class Listener : ICmdSubscriber {
        public readonly List<string> errors = new();
        public void OnNext(UCommand cmd, bool isUndo) {
            if (cmd is ErrorMessageNotification e) {
                errors.Add($"{e.message} {e.e}");
                Console.Error.WriteLine($"ERROR: {e.message} {e.e}");
            } else if (cmd is ProgressBarNotification p && !string.IsNullOrEmpty(p.Info)) {
                Console.WriteLine(p.Info);
            }
        }
    }

    // Run queued UI-thread work until done() holds; false on timeout.
    static bool Pump(Func<bool> done, TimeSpan timeout) {
        var deadline = DateTime.Now + timeout;
        while (!done()) {
            if (DateTime.Now > deadline) {
                return false;
            }
            if (queue.TryTake(out var action, 50)) {
                action();
            }
        }
        return true;
    }

    // The part's latest phrase build has landed (UVoicePart.WaitPhraseSource is internal).
    static bool PhrasesReady(OpenUtau.Core.Ustx.UVoicePart part) {
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.NonPublic;
        var type = typeof(OpenUtau.Core.Ustx.UVoicePart);
        long requested = (long)type.GetField("phraseGeneration", flags).GetValue(part);
        long applied = (long)type.GetField("phraseAppliedGeneration", flags).GetValue(part);
        return part.PhonemesUpToDate && applied >= requested && part.renderPhrases.Count > 0;
    }

    public static int Run(string ouDir, string ustx, string wav, string singerId, bool pitchModel,
            string saveUstx, bool saveOnly, bool gpu, string phonemesJson) {
        // PathManager puts the data folder next to the running exe; point it at OpenUtau's.
        var pm = PathManager.Inst;
        typeof(PathManager).GetProperty("DataPath").SetValue(pm, ouDir);
        typeof(PathManager).GetProperty("CachePath").SetValue(pm, Path.Combine(ouDir, "Cache"));
        OpenUtau.Core.Util.Preferences.Default.OnnxRunner = gpu ? string.Empty : "CPU";

        Serilog.Log.Logger = new Serilog.LoggerConfiguration().MinimumLevel.Warning()
            .WriteTo.Sink(new ConsoleSink()).CreateLogger();

        // As the app does at startup: voicebanks' character.txt may be Shift-JIS.
        System.Text.Encoding.RegisterProvider(System.Text.CodePagesEncodingProvider.Instance);
        var mainThread = Thread.CurrentThread;
        var scheduler = new QueueScheduler();
        OpenUtau.Classic.ToolsManager.Inst.Initialize();
        DocManager.Inst.Initialize(mainThread, scheduler);
        DocManager.Inst.PostOnUIThread = action => queue.Add(action);
        SingerManager.Inst.Initialize();
        PlaybackManager.Inst.AudioOutput = new NoAudioOutput();
        var listener = new Listener();
        DocManager.Inst.AddSubscriber(listener);

        var project = OpenUtau.Core.Format.Formats.ReadProject(new[] { ustx });
        if (project == null) {
            Console.Error.WriteLine($"could not read {ustx}");
            return 1;
        }
        foreach (var track in project.tracks) {
            if (singerId != null) {
                track.Singer = SingerManager.Inst.GetSinger(singerId);
            }
            if (track.Singer == null || !track.Singer.Found) {
                Console.Error.WriteLine($"singer not found: {singerId ?? track.singer}");
                return 1;
            }
            Console.WriteLine($"track {track.TrackNo}: {track.Singer.Name}, {track.Phonemizer?.GetType().Name}");
        }
        DocManager.Inst.ExecuteCmd(new LoadProjectNotification(project));

        // Pump the UI queue until every part is phonemized and its phrases are built.
        var parts = project.parts.OfType<OpenUtau.Core.Ustx.UVoicePart>().ToList();
        if (!Pump(() => parts.All(PhrasesReady), TimeSpan.FromMinutes(10))) {
            Console.Error.WriteLine("timed out waiting for the phonemizer");
            return 1;
        }
        foreach (var part in parts) {
            Console.WriteLine($"part {part.name}: {part.notes.Count} notes, {part.phonemes.Count} phonemes");
            Console.WriteLine("  " + string.Join(" ", part.phonemes.Select(p => p.phoneme)));

        }

        if (pitchModel) {
            foreach (var part in parts) {
                // Runs the pitch model off the UI thread, then posts one PITD curve edit to it.
                var load = Task.Run(() => new OpenUtau.Core.Editing.LoadRenderedPitch()
                    .Run(project, part, new List<OpenUtau.Core.Ustx.UNote>(), DocManager.Inst));
                // Generous waits: with several parts, earlier parts' renders share the CPU.
                string stage = "the pitch model";
                bool ok = Pump(() => load.IsCompleted, TimeSpan.FromMinutes(30));
                if (ok && load.IsFaulted && load.Exception.ToString().Contains("no pitch predictor")) {
                    // Voicebanks without a pitch model (POTG) sing OpenUtau's note-to-note pitch.
                    Console.WriteLine($"part {part.name}: the singer has no pitch model; notes' own pitch");
                    continue;
                }
                if (ok && !load.IsFaulted) {
                    stage = "the PITD curve edit";
                    ok = Pump(() => part.curves.Any(c => c.abbr == OpenUtau.Core.Format.Ustx.PITD && c.xs.Count > 0),
                        TimeSpan.FromMinutes(10));
                }
                if (ok && !load.IsFaulted) {
                    stage = "the phrases";
                    ok = Pump(() => PhrasesReady(part), TimeSpan.FromMinutes(30));
                }
                if (!ok || load.IsFaulted) {
                    Console.Error.WriteLine($"pitch model failed on part {part.name} " +
                        $"({(load.IsFaulted ? load.Exception.ToString() : "timed out waiting for " + stage)})");
                    return 1;
                }
                var pitd = part.curves.First(c => c.abbr == OpenUtau.Core.Format.Ustx.PITD);
                Console.WriteLine($"part {part.name}: pitch model wrote {pitd.xs.Count} PITD points, " +
                    $"{pitd.ys.Min()}..{pitd.ys.Max()} cents");
            }
        }
        if (phonemesJson != null) {
            // Where the phonemizer put each phoneme: for rules that adjust phoneme timing.
            var rows = new List<string>();
            foreach (var part in parts) {
                foreach (var ph in part.phonemes) {
                    // index: the phoneme's place within its note, as phoneme overrides count it.
                    rows.Add($"{{\"part\": {part.trackNo}, \"note\": {ph.Parent.position}, \"index\": {ph.index}, " +
                        $"\"position\": {ph.position}, \"duration\": {ph.Duration}, " +
                        $"\"phoneme\": {System.Text.Json.JsonSerializer.Serialize(ph.phoneme)}}}");
                }
            }
            File.WriteAllText(Path.GetFullPath(phonemesJson), "[\n" + string.Join(",\n", rows) + "\n]\n");
            Console.WriteLine($"phonemes -> {phonemesJson}");
        }
        if (saveUstx != null) {
            OpenUtau.Core.Format.Ustx.Save(Path.GetFullPath(saveUstx), project);
            Console.WriteLine($"saved {saveUstx}");
            if (saveOnly) {
                return 0;
            }
        }

        var export = PlaybackManager.Inst.RenderMixdown(project, wav);
        while (!export.IsCompleted) {
            if (queue.TryTake(out var action, 100)) {
                action();
            }
        }
        while (queue.TryTake(out var rest)) {
            rest();
        }
        if (listener.errors.Count > 0 || !File.Exists(wav)) {
            return 1;
        }
        Console.WriteLine($"wrote {wav}");
        return 0;
    }

    // PlaybackManager stops playback on project load; it needs an output, even a silent one.
    sealed class NoAudioOutput : OpenUtau.Audio.IAudioOutput {
        public NAudio.Wave.PlaybackState PlaybackState => NAudio.Wave.PlaybackState.Stopped;
        public int DeviceNumber => 0;
        public void SelectDevice(Guid guid, int deviceNumber) { }
        public void Init(NAudio.Wave.ISampleProvider sampleProvider) { }
        public void Pause() { }
        public void Play() { }
        public void Stop() { }
        public long GetPosition() => 0;
        public List<OpenUtau.Audio.AudioOutputDevice> GetOutputDevices() => new();
    }

    sealed class ConsoleSink : Serilog.Core.ILogEventSink {
        public void Emit(Serilog.Events.LogEvent e) => Console.Error.WriteLine($"[{e.Level}] {e.RenderMessage()} {e.Exception}");
    }
}
