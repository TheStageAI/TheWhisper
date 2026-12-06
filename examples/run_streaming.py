import argparse
import logging
import warnings

from thestage_speechkit.streaming import (
    FileStream,
    MicStream,
    StdoutStream,
    StreamingPipeline,
)

try:
    from transformers.utils import logging as hf_logging
except ImportError:
    hf_logging = None

parser = argparse.ArgumentParser()
parser.add_argument("--use-mic", action="store_true")
parser.add_argument(
    "--step-size",
    type=float,
    default=0.05,
    help="Size of small audio chunks in seconds fed into the streaming pipeline",
)
parser.add_argument(
    "--process-window",
    type=float,
    default=0.5,
    help="Minimum accumulated audio (in seconds) before running ASR processing",
)
parser.add_argument(
    "--language",
    type=str,
    default="en",
    help="Language of the audio",
)
parser.add_argument(
    "--audio-file",
    type=str,
    default="example_speech.wav",
    help="Path to the audio file to transcribe",
)
parser.add_argument(
    "--platform",
    type=str,
    default="apple",
    help="Platform name: apple or nvidia",
)
parser.add_argument(
    "--streaming-algorithm",
    type=str,
    default="THESTAGE_V5_5",
    help="Apple SDK streaming commit algorithm: THESTAGE_V5_5 (default), THESTAGE_V6, THESTAGE_V5, or NAIVE (shorthands v5.5, v6, v5, naive also accepted)",
)
args = parser.parse_args()

# Silence Transformers logs when installed (NVIDIA path)
if hf_logging is not None:
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
    logging.getLogger("transformers").setLevel(logging.ERROR)

warnings.filterwarnings(
    "ignore",
    message=r"Whisper did not predict an ending timestamp.*",
    category=UserWarning,
)

streaming_model = StreamingPipeline(
    model="TheStageAI/thewhisper-large-v3-turbo",
    chunk_length_s=10,
    platform=args.platform,
    language=args.language,
    min_process_chunk_s=args.process_window,
    streaming_algorithm=args.streaming_algorithm,
)

if args.use_mic:
    audio_stream = MicStream(step_size_s=args.step_size)
else:
    audio_stream = FileStream(args.audio_file, step_size_s=args.step_size)

full_approved_text = ""
green = "\033[92m"
yellow = "\033[93m"
reset = "\033[0m"


def _render_step(approved, assumption):
    global full_approved_text
    approved_text = "".join([token["text"] for token in approved])
    assumption_text = "".join([token["text"] for token in assumption])
    full_approved_text += approved_text
    if approved_text or assumption_text:
        output = ""
        if full_approved_text:
            output += f"{green}{full_approved_text}{reset}"
        if assumption_text:
            output += f"{yellow}{assumption_text}{reset}"
        print(output)


try:
    while True:
        chunk = audio_stream.next_chunk()
        if chunk is not None:
            approved, assumption = streaming_model(chunk)
            _render_step(approved, assumption)
        else:
            approved, assumption = streaming_model.flush()
            _render_step(approved, assumption)
            break
except KeyboardInterrupt:
    approved, assumption = streaming_model.flush()
    _render_step(approved, assumption)
finally:
    audio_stream.close()
    streaming_model.close()
