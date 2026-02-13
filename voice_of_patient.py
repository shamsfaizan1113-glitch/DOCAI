#setup audio recorder
#setup speech to text model

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

#Step1: Setup Audio recorder (ffmpeg & portaudio)
# ffmpeg, portaudio, pyaudio
import logging
import speech_recognition as sr
from pydub import AudioSegment
from io import BytesIO

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def record_audio(file_path, timeout=20, phrase_time_limit=None, device_keyword='microphone'):
    """
    Record audio from the microphone and save it as an MP3 (or WAV fallback).

    Returns True on success, False on failure.
    """
    recognizer = sr.Recognizer()

    try:
        # try to auto-select a microphone containing device_keyword
        mic_index = None
        mic_names = None
        try:
            mic_names = sr.Microphone.list_microphone_names()
            for i, name in enumerate(mic_names):
                if device_keyword.lower() in name.lower():
                    mic_index = i
                    break
        except Exception:
            mic_names = None

        if mic_index is not None:
            src = sr.Microphone(device_index=mic_index)
            logging.info(f"Using microphone [{mic_index}]: {mic_names[mic_index]}")
        else:
            src = sr.Microphone()
            logging.info("Using default microphone")

        with src as source:
            logging.info("Adjusting for ambient noise...")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            logging.info("Start speaking now...")

            try:
                audio_data = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            except sr.WaitTimeoutError:
                logging.error("Listening timed out waiting for phrase to start.")
                return False

            logging.info("Recording complete.")

            wav_data = audio_data.get_wav_data()
            if not wav_data or len(wav_data) < 44:
                logging.error("Recorded audio is empty or too short.")
                try:
                    wav_debug = file_path.replace('.mp3', '.wav')
                    with open(wav_debug, 'wb') as f:
                        f.write(wav_data or b'')
                    logging.info(f"Saved raw wav for debugging: {wav_debug}")
                except Exception as e:
                    logging.error(f"Failed to save raw wav: {e}")
                return False

            # Try exporting to mp3 using pydub (requires ffmpeg). Fallback to saving raw wav bytes.
            try:
                audio_segment = AudioSegment.from_wav(BytesIO(wav_data))
                audio_segment.export(file_path, format="mp3", bitrate="128k")
                logging.info(f"Audio saved to {file_path}")
                return True
            except Exception as e:
                logging.error(f"Failed to export mp3 with pydub: {e}")
                try:
                    wav_path = file_path if file_path.lower().endswith('.wav') else file_path.replace('.mp3', '.wav')
                    with open(wav_path, 'wb') as f:
                        f.write(wav_data)
                    logging.info(f"WAV fallback saved to {wav_path}")
                    return True
                except Exception as e2:
                    logging.error(f"Failed to save fallback wav: {e2}")
                    return False

    except Exception as e:
        logging.error(f"An error occurred: {e}")
        return False


audio_filepath="patient_voice_test_for_patient.mp3"
record_audio(file_path=audio_filepath)

#Step2: Setup Speech to text–STT–model for transcription
import os
from groq import Groq

GROQ_API_KEY=os.environ.get("GROQ_API_KEY")
stt_model="whisper-large-v3"

def transcribe_with_groq(stt_model, audio_filepath, GROQ_API_KEY):
    """
    Transcribe audio using Groq's Whisper model.
    Automatically selects a valid non-empty audio file (MP3 or WAV).
    """
    if not GROQ_API_KEY:
        logging.error("GROQ_API_KEY is not set. Please set it in your .env file.")
        return None
    
    # Find a valid non-empty audio file
    candidates = [
        audio_filepath,  # Original path (usually .mp3)
        audio_filepath.replace('.mp3', '.wav')  # Fallback WAV path
    ]
    
    selected_file = None
    for path in candidates:
        if os.path.exists(path):
            file_size = os.path.getsize(path)
            if file_size > 0:
                selected_file = path
                logging.info(f"Found valid audio file: {path} ({file_size} bytes)")
                break
            else:
                logging.warning(f"File exists but is empty: {path}")
    
    if not selected_file:
        logging.error(f"No valid audio file found. Tried: {candidates}")
        return None
    
    try:
        client = Groq(api_key=GROQ_API_KEY)
        logging.info(f"Opening audio file: {selected_file}")
        
        with open(selected_file, "rb") as audio_file:
            logging.info("Sending audio to Groq for transcription...")
            transcription = client.audio.transcriptions.create(
                model=stt_model,
                file=audio_file,
                language="en"
            )
        
        logging.info("Transcription complete!")
        return transcription.text
    
    except Exception as e:
        logging.error(f"Transcription error: {e}")
        return None

# Run transcription after recording
if os.path.exists(audio_filepath) or os.path.exists(audio_filepath.replace('.mp3', '.wav')):
    logging.info(f"Starting transcription...")
    result = transcribe_with_groq(stt_model, audio_filepath, GROQ_API_KEY)
    if result:
        print("\n" + "="*60)
        print("TRANSCRIPTION RESULT:")
        print("="*60)
        print(result)
        print("="*60)
    else:
        logging.error("Transcription failed or could not be completed.")
else:
    logging.error("No audio file found to transcribe.")
