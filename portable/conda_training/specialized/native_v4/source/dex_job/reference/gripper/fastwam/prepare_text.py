from smoke import config
from scripts.precompute_text_embeds import main
main.__wrapped__(config())
