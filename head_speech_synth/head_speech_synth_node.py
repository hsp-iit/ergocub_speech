from openai import AzureOpenAI
import pygame
import io
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import httpx
import os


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

class SynthesizerNode(Node):
    def __init__(self):
        super().__init__('synthesizer_node')
        self.text_sub = self.create_subscription(String, "/llm_chat_node/llm_response", self.synthesize_to_speaker, 10)
        # Setup the proxy
        #self.proxy_url = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
        self.proxy_url = None   # We don't need proxy
        # We create a custom httpx client to pass to AzureOpenAI
        self.http_client = httpx.Client(proxies=self.proxy_url) if self.proxy_url else httpx.Client()
        # AZURE SPEECH CONFIGURATION -> TTS
        config = load_config('/usr/local/src/robot/hsp/config.env')
        self.voice_type = "fable" # Options: alloy, echo, fable, onyx, nova, shimmer
        self.model_id = config['DEPLOYMENT_TTS_ID']
        self.azure_client = AzureOpenAI(
            api_key=config['AZURE_API_KEY'],  
            api_version=config['AZURE_API_VERSION_TTS'],
            azure_endpoint=f"{config['AZURE_ENDPOINT']}",
            http_client=self.http_client
        )
        pygame.mixer.init() #initialize the mixer for audio
        self.get_logger().info("Synthesizer Node Initialized and ready to receive messages.")

    def synthesize_to_speaker(self, msg : String):
        text = msg.data

        # TODO: check string and handle errors
        if not text:
            self.get_logger().error("Received empty text message.")
            return

        # Synthesize
        response = self.azure_client.audio.speech.create(
            model=self.model_id, 
            voice=self.voice_type,
            input=text
        )
        # We use a byte stream to avoid saving a file
        audio_data = io.BytesIO(response.content)
        pygame.mixer.music.load(audio_data)
        pygame.mixer.music.play()

        # Wait for playback to finish
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
        
        

def main():
    rclpy.init()
    node=SynthesizerNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
