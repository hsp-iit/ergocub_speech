import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import numpy as np
import pyaudio
import torch
import io
import wave
import threading
import httpx
from openai import AzureOpenAI
from silero_vad import VADIterator

def load_config(file_path):
    config = {}
    with open(file_path, 'r') as f:
        for line in f:
            # Remove any leading/trailing whitespace, including newline characters
            line = line.strip()
            if line and '=' in line:
                # Split the line into key and value
                key, value = line.split('=', 1)
                config[key.strip()] = value.strip()
    return config 

class WhisperTranscriberNode(Node):
    def __init__(self):
        super().__init__('whisper_transcriber')

        # Azure Conf
        config = load_config('/usr/local/src/robot/hsp/config.env')
        self.api_key = config['AZURE_WHISPER_API_KEY']
        self.endpoint = config['AZURE_WHISPER_ENDPOINT'] # No trailing slash
        self.deployment_id = config['AZURE_DEPLOYMENT_WHISPER_ID']
        self.api_version = config['AZURE_API_VERSION_WHISPER']
        self.client = AzureOpenAI(
            api_key=self.api_key,
            api_version=self.api_version,
            azure_endpoint=self.endpoint,
            http_client=httpx.Client() # proxy compatibility
        )

        # Audio conf
        self.RATE = 16000
        self.CHUNK = 512 # Silero requirement for 16kHz
        
        # Silero VAD
        self.model, _ = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False
        )
        self.vad_iterator = VADIterator(self.model, sampling_rate=self.RATE)

        # Pub
        self.publisher_ = self.create_publisher(String, 'transcribed_text', 10)
        
        # Threading
        self.listening = True
        self.thread = threading.Thread(target=self.vad_loop, daemon=True)
        self.thread.start()
        
        self.get_logger().info("Silero VAD + Whisper Node is active.")

    def vad_loop(self):
        """Background thread to process mic stream and trigger Azure."""
        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.RATE,
            input=True,
            frames_per_buffer=self.CHUNK
        )

        wav_data = bytearray()
        self.get_logger().info("Microphone open. Listening...")

        try:
            while self.listening:
                audio_chunk = stream.read(self.CHUNK, exception_on_overflow=False)
                
                # Convert to float32 for Silero
                audio_int16 = np.frombuffer(audio_chunk, np.int16)
                audio_float32 = audio_int16.astype(np.float32) / 32768.0
                
                # Run VAD
                speech_dict = self.vad_iterator(torch.from_numpy(audio_float32))

                if speech_dict:
                    if "start" in speech_dict:
                        self.get_logger().info("Speech detected...")
                        wav_data = bytearray(audio_chunk)
                    
                    elif "end" in speech_dict:
                        self.get_logger().info("End of speech. Transcribing...")
                        self.process_and_publish(wav_data)
                        wav_data = bytearray()
                        self.vad_iterator.reset_states()

                elif len(wav_data) > 0:
                    wav_data.extend(audio_chunk)

        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()

    def process_and_publish(self, audio_bytes):
        """Sends bytes to Azure and publishes the string result."""
        try:
            # Wrap bytes in a virtual WAV file
            buffer = io.BytesIO()
            with wave.open(buffer, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.RATE)
                wf.writeframes(audio_bytes)
            buffer.name = "audio.wav" # Azure needs this extension hint
            buffer.seek(0)

            # API Call
            response = self.client.audio.transcriptions.create(
                model=self.deployment_id,
                file=buffer
            )

            if response.text:
                msg = String()
                msg.data = response.text.strip()
                self.publisher_.publish(msg)
                self.get_logger().info(f"Published: {msg.data}")

        except Exception as e:
            self.get_logger().error(f"Azure Error: {str(e)}")

def main(args=None):
    rclpy.init(args=args)
    node = WhisperTranscriberNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.listening = False
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()