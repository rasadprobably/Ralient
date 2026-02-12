 0) What you’re building

* **Discord bot** that replies automatically in specific channels (no mention needed)
* Uses **two local models via Ollama**:

  * **Text LLM**: `qwen2.5:7b-instruct`
  * **Vision LLM**: `qwen2.5vl:3b`
* Pipeline:

  * If message has image → VLM extracts JSON → tools (decode/hash/url) → Text model reasons
  * If text only → Text model responds



 1) Install prerequisites

 A) Install Python

Use **Python 3.11 or 3.12** (recommended).

* Don’t use bleeding-edge Python 3.14 for this kind of stack yet.

After installing, verify:

```bash
python --version
pip --version
```

 B) Install Ollama

Install Ollama for Windows, then verify:

```bash
ollama --version
```



 2) Pull the models in Ollama

Run:

```bash
ollama pull qwen2.5:7b-instruct
ollama pull qwen2.5vl:3b
```

Verify they exist:

```bash
ollama list
```

Also verify the API sees them:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags | ConvertTo-Json -Depth 5
```

You should see both models.



 3) Create the bot in Discord Developer Portal

1. Go to Discord Developer Portal → Applications → New Application
2. Bot tab → **Add Bot**
3. Copy the **Bot Token** (keep it secret)
4. Turn ON these privileged intents:

   * ✅ MESSAGE CONTENT INTENT

 Invite the bot to your server

OAuth2 → URL Generator:

* Scopes: `bot`
* Bot permissions:

  * Read Messages/View Channels
  * Send Messages
  * Read Message History

Open the generated invite URL and add it to your server.



 4) Create your project folder

Example:

```
C:\Users\You\Desktop\Ralient\
```

Inside it, create:

* `bot.py`
* `.env`
* (optional) `.venv/` (virtual environment)



 5) Create and activate a virtual environment (recommended)

In the project folder:

 PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then activate again.



 6) Install Python dependencies

```bash
pip install -U pip
pip install discord.py python-dotenv pillow requests
```

(You don’t need aiohttp for this version because we use `asyncio.to_thread`.)



 7) Fill in `.env`

Create a file named **.env** in the same folder as `bot.py`:

```env
DISCORD_TOKEN=PASTE_YOUR_DISCORD_BOT_TOKEN_HERE

 Only respond in these channels (IDs)
ALLOWED_CHANNEL_IDS=123456789012345678,234567890123456789

OLLAMA_CHAT_URL=http://localhost:11434/api/chat

TEXT_MODEL=qwen2.5:7b-instruct
VISION_MODEL=qwen2.5vl:3b

MAX_IMAGE_EDGE=896
MEMORY_TURNS=8
```

 How to get Channel IDs

Discord → Settings → Advanced → Enable **Developer Mode**
Right click a channel → **Copy Channel ID**

Put those IDs into `ALLOWED_CHANNEL_IDS`.



 8) Put the code into `bot.py`

Use the “upgraded first code” I gave you (the one with):

* requests in thread (`asyncio.to_thread`)
* robust JSON parse
* JSON repair fallback
* channel lock

Paste it into `bot.py`.



 9) Run Ollama + run the bot

 Make sure Ollama is running

Ollama should be open (tray) or run:

```bash
ollama serve
```

 Run the bot

From your venv-activated terminal:

```bash
python bot.py
```

You should see:

* “Logged in as …”
* Allowed channels list
* Models list



 10) Test in Discord

 Text test

In an allowed channel:

* `hello`
* `explain malware`
* `what is a RAT`

 Image test

Send a screenshot + message like:

* “analyze this image”
* “what error is this and how do I fix it?”



 11) Common issues + quick fixes

 A) Bot doesn’t respond

* Ensure you’re messaging in one of the **allowed channels**
* Check the bot has permission to read/send in that channel
* Ensure MESSAGE CONTENT INTENT is enabled in portal

 B) “heartbeat blocked” warnings

This is fixed in the upgraded code (requests runs in thread).
If you still see it, you’re running an older version.

 C) Vision is slow

Totally normal on dense screenshots.
Speed knobs (in `.env` or code):

* `MAX_IMAGE_EDGE=832` (faster)
* `VISION_OPTIONS["num_predict"]=200` (faster)

 D) “Extractor output had no JSON object”

Fixed by the JSON repair step. If it still happens:

* Increase `VISION_OPTIONS["num_predict"]` from 240 → 280
* Make sure your prompt still says “JSON only”

