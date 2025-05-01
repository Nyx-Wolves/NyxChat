import threading
import time
import logging
from datetime import datetime
import argparse
import torch

# Local imports from our modules
from audio.vad import VADListener, load_silero_vad
from audio.stt import SileroSTT
from audio.tts import SileroTTS
from llm.ollama import OllamaClient
from face_animation.face import FaceAnimator

class CommandRouter:
    def __init__(self):
        self.commands = {
            "first aid": self.first_aid_protocol,
            "recon": self.area_recon_response,
            "evacuation": self.evacuation_sop,
            "check pressure": self.pressure_sop,
            "emergency shut down": self.emergency_sop,
        
        }

    def route(self, text):
        for keyword, handler in self.commands.items():
            if keyword in text.lower():
                return handler(text)
        return None

    def first_aid_protocol(self, _):
        return "Apply pressure. Use field bandage. Alert medics."

    def area_recon_response(self, _):
        return "Sector clear. Maintain surveillance."

    def evacuation_sop(self, _):
        return "Initiate evac protocol Alpha. Use northeast exit."
    
    def pressure_sop(self, _):
        return "Pressure on the Valve is 10 bar and Normal."
    
    def emergency_sop(self, _):
        return "All valves shutdown and notified command centre"
    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-gui", action="store_true", help="Run without face GUI")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Optional face UI
    face_animator = None
    if not args.no_gui:
        face_animator = FaceAnimator(
            face_image_path="assets/Face2.png",
            mouth_image_path="assets/Mouth2.png",
            window_size=(800, 600),
            min_scale=1.0,
            max_scale=2.5
        )
        face_thread = threading.Thread(target=face_animator.run, daemon=True)
        face_thread.start()

    logging.info("-> Loading Silero VAD model...")
    vad_model = load_silero_vad()

    stt_model = SileroSTT(device=device)
    tts_model = SileroTTS(device=device, sample_rate=24000)

    ollama_client = OllamaClient(url="http://localhost:11434/api/chat",
                                 model="llama3.2:1b",
                                 stream=True)

    command_router = CommandRouter()

    # System prompt for commander behavior
    system_prompt = (
        "You are an Manufacturing Plant Manager assisting shopfloor employees"
        "Respond with a single sentence. Be brief, tactical, and clear. "
        "No fluff. If the query is irrelevant, respond with 'Not relevant.'"
    )

    # Track conversation history
    conversation_history = [{"role": "system", "content": system_prompt}]

    def on_speech_detected(raw_bytes):
        vad_listener.disable_vad()

        recognized_text = stt_model.run_stt(raw_bytes, sample_rate=16000)
        logging.info("-> User said: %s", recognized_text)

        if not recognized_text.strip():
            vad_listener.enable_vad()
            return

        # Enrich context
        # now = datetime.now().strftime("%H:%M %p")
        # location = "Sector B4"
        # prompt = f"[Time: {now} | Location: {location}]\nCommander mode. Query: {recognized_text}"

        # Check command router
        custom_response = command_router.route(recognized_text)
        if custom_response:
            llm_response = custom_response
        else:
            conversation_history.append({"role": "user", "content": recognized_text})
            llm_response = ollama_client.query(recognized_text)
            conversation_history.append({"role": "assistant", "content": llm_response})

        if not llm_response.strip():
            vad_listener.enable_vad()
            return

        # Limit TTS input to avoid crashing on long outputs
        short_response = llm_response.strip().split(". ")[0][:500]
        audio_data = tts_model.synthesize(short_response)

        def amplitude_callback(ampl):
            if face_animator:
                face_animator.update_amplitude(ampl)

        tts_model.play_audio_with_amplitude(audio_data, amplitude_callback)
        vad_listener.enable_vad()

    vad_listener = VADListener(
        sample_rate=16000,
        chunk_sec=0.5,
        speech_pause_sec=1.0,
        device_index=None,
        vad_device=vad_model,
        on_speech_callback=on_speech_detected
    )

    logging.info("-> Starting the VAD listener...")
    try:
        vad_listener.start()
    except KeyboardInterrupt:
        logging.info("Shutting down...")
        vad_listener.stop()
        if face_animator:
            face_animator.stop()

if __name__ == "__main__":
    main()
