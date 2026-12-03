from pydantic import BaseModel, Field
from ...utils import truncate_text
import subprocess
    
class ExpandFrameData(BaseModel):
    """Show the payload contained in a frame."""
    frame_number: int = Field(...)

    def run(self, pcap_file):
        try:
            with open(pcap_file, 'rb') as f:
                pcap_bytes = f.read()
            result = subprocess.run(
                ['tshark', '-r', '-', '-Y', f"frame.number=={self.frame_number}", '-T', 'fields', '-e', 'data'],
                input=pcap_bytes,
                capture_output=True,
                check=True
            )
            out = truncate_text(result.stdout.decode(errors='replace'))
        except (OSError, subprocess.CalledProcessError) as e:
            out = f"Error: {e}"
        if len(out)==0:
            out = "The frame does not contain DATA."
        return out