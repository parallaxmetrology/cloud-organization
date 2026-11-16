"""Shared helper: embed an illustration from out/writeup_fig/ in a lab book entry (base64, self-contained)."""
import base64


def fig(name, cap):
    b = base64.b64encode(open(f'out/writeup_fig/{name}.jpg', 'rb').read()).decode()
    return f'<figure><img src="data:image/jpeg;base64,{b}" style="max-width:100%" alt="{cap[:120]}"><figcaption>{cap} Illustration only; the numbers in this entry come from the full sample.</figcaption></figure>'
