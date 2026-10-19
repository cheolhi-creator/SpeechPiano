# Intelligibility check: runs the Windows speech recognizer over rendered WAVs.
# Usage: python tools/render_eval.py; powershell -File tools/asr_check.ps1
param([string]$Dir = "$PSScriptRoot\..\samples\eval")
Add-Type -AssemblyName System.Speech
$sentences = Get-Content "$Dir\sentences.txt"
$choices = New-Object System.Speech.Recognition.Choices
$choices.Add([string[]]$sentences)
$closed = New-Object System.Speech.Recognition.GrammarBuilder($choices)

function Recognize($wav, $grammar) {
  $eng = New-Object System.Speech.Recognition.SpeechRecognitionEngine([Globalization.CultureInfo]'en-US')
  $eng.LoadGrammar($grammar)
  $eng.UpdateRecognizerSetting("CFGConfidenceRejectionThreshold", 0)
  $eng.SetInputToWaveFile($wav)
  $r = $eng.Recognize()
  $eng.Dispose()
  return $r
}

$hits = 0; $wordHits = 0; $wordTotal = 0
for ($i = 0; $i -lt $sentences.Count; $i++) {
  $wav = "$Dir\$i.wav"
  $ref = $sentences[$i].ToLower()
  $c = Recognize $wav (New-Object System.Speech.Recognition.Grammar($closed))
  $d = Recognize $wav (New-Object System.Speech.Recognition.DictationGrammar)
  $cText = if ($c) { $c.Text } else { "" }
  $dText = if ($d) { $d.Text.ToLower() } else { "" }
  if ($cText -eq $sentences[$i]) { $hits++ }
  $hyp = $dText -split '\W+'
  foreach ($w in ($ref -split '\W+')) { if ($w) { $wordTotal++; if ($hyp -contains $w) { $wordHits++ } } }
  "{0,-48} closed:{1,-5} dict: {2}" -f $sentences[$i], ($cText -eq $sentences[$i]), $dText
}
"closed-set: $hits/$($sentences.Count)   dictation words found: $wordHits/$wordTotal"
