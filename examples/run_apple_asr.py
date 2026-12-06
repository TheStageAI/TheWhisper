import argparse

from thestage_speechkit.apple import ASRPipeline

parser = argparse.ArgumentParser()
parser.add_argument(
    "--audio-file",
    type=str,
    default="example_speech.wav",
    help="Path to the audio file to transcribe",
)
parser.add_argument(
    "--model",
    type=str,
    default="TheStageAI/thewhisper-large-v3-turbo",
    help="TheStage AI model repository ID",
)
parser.add_argument(
    "--language",
    type=str,
    default="en",
    help="Language code of the audio (e.g. 'en', 'de', or 'auto')",
)
args = parser.parse_args()

chunk_length_s = 10
pipe = ASRPipeline(
    args.model,
    chunk_length_s=chunk_length_s,
    model_size="S",
)
generate_kwargs = {
    "max_new_tokens": 128,
    "num_beams": 1,
    "do_sample": False,
    "use_cache": True,
    "language": args.language,
    "task": "transcribe",
}
output = pipe(
    args.audio_file,
    chunk_length_s=chunk_length_s - 1,
    generate_kwargs=generate_kwargs,
    return_timestamps="word",
)
print(output)
