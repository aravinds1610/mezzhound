# Lending your Mac to my robot project

## What the project is

It is called mezzhound. It is a robot that exists only in a simulator (NVIDIA Isaac Sim) on my Ubuntu laptop; there is no real one. It is a four-legged Unitree Go2 with a small arm (D1) on its back, in a two-floor warehouse joined by a ramp.

The goal: I type "bring the blue box to the dock", and it finds the box, picks it up and carries it there, changing floors if needed.

Today it walks up and down between the floors, and its arm moves on command. Finding its way, picking things up and the "brain" are not built yet.

The brain is an AI model that can read text and look at pictures (Qwen3-VL 8B). It gets my instruction and a camera picture and picks the next step from a fixed list (go to a place, look, pick, place). My laptop checks that step and carries it out. The simulation fills my laptop's graphics memory, so **I would like the model to run on your Mac**. It will only answer a short request every few seconds while I am testing. There is no rush, but testing the connection early helps.

## What I need from you

- [ ] Install **Tailscale** (a free private network between our two computers).
- [ ] Install **Ollama** (a free app that runs AI models) and download the model.
- [ ] Send me two things: a **share link** and your Mac's **Tailscale address**.
- [ ] When I am testing: Mac plugged in, awake, Ollama and Tailscale running.

**Time:** about 20 to 30 minutes of your time, plus the download.
**Needs:** macOS 14 (Sonoma) or newer, about 10 GB of free disk. The model is a 6 GB download and uses several GB of memory while in use; your 24 GB is enough.
**What it does not do:** your normal internet stays as it is. I get no login to your Mac and Ollama gives me no way to browse your files. I can only reach this one Mac, not your other devices. If **File Sharing** or **Remote Login** is on (System Settings > General > Sharing), I could reach its password prompt too, so switch them off if you do not use them.

## Steps

**About the Terminal:** it is an app where you type commands. Press Cmd + Space, type `Terminal`, press Enter. For each grey box below, paste the line, press Enter, and wait until you can type again.

### 1. Install Tailscale

Download it from <https://tailscale.com/download/mac> (the "Standalone" version, if asked), open the file and follow the installer. Allow the VPN configuration when asked, then sign up with an account you already have, such as Google or Apple.

**You should see:** a Tailscale icon in the menu bar (top right). Click it: under "This Device" is an address starting with `100.`. Write it down. Below, I write it as `100.x.y.z`; always type your own numbers.

### 2. Share this Mac with me

1. Open <https://console.tailscale.com/admin/machines> and sign in the same way.
2. In your Mac's row, open the **...** menu and choose **Share**.
3. Choose the **Copy invite link** tab, leave "Reusable link" off, and click **Copy share link**.
4. Send me the link and the `100.` address in a private message. Treat the link like a password. It expires after 30 days if unused.

This shares only this one machine. Do **not** use "invite user", which would let me into your whole network.

### 3. Install Ollama and get the model

Download it from <https://ollama.com/download>, open the file, drag Ollama into Applications and open it. If it asks to install its command line tool, say yes. Then in Terminal:

```bash
ollama pull qwen3-vl:8b-instruct
```

Downloads the model. **You should see:** progress bars, ending in `success`.

```bash
ollama run qwen3-vl:8b-instruct "Say hello in five words"
```

Asks the model a question. **You should see:** an answer. The first one is slower.

### 4. Let me reach Ollama

Ollama normally listens only to your own Mac. This makes it listen on your Tailscale address instead, not on your Wi-Fi or the internet. It has **no password**, so this matters.

In Ollama's **Settings**, make sure **"Expose Ollama to the network" is OFF** (turning it on would open it to your Wi-Fi). Check Tailscale is connected. Then:

```bash
launchctl setenv OLLAMA_HOST "100.x.y.z:11434"
```

Tells Ollama which address to use. **You should see:** nothing, which is normal.

Now click the Ollama icon in the menu bar, choose **Quit Ollama**, and then:

```bash
open -a Ollama
```

Starts Ollama again with the new address. Wait about 10 seconds.

```bash
curl http://100.x.y.z:11434
```

Checks that it answers there. **You should see:** `Ollama is running`. You are done; tell me.

**After every restart of the Mac, repeat step 4.** The setting is forgotten.

**Note:** from now on, other `ollama` commands need the address in front, like this:

```bash
OLLAMA_HOST=100.x.y.z:11434 ollama ps
```

Shows whether the model is loaded. An empty list is normal; it unloads after 5 minutes without requests.

## While I am testing

Keep the Mac plugged in with the lid open, and run:

```bash
caffeinate -is
```

Stops the Mac going to sleep. **You should see:** nothing; it just sits there. Leave that window open. Press Ctrl + C when we are finished.

## Pausing and removing

**Pause:** choose **Quit Ollama** from its menu bar icon. To resume, open Ollama again.

**Remove everything:**

1. On the [Machines page](https://console.tailscale.com/admin/machines), open **Share** for your Mac and revoke my access.
2. Quit Ollama, then paste these one at a time. `sudo` asks for your Mac password (nothing shows while you type). The last line deletes the downloaded models.

   ```bash
   launchctl unsetenv OLLAMA_HOST
   sudo rm -rf /Applications/Ollama.app
   sudo rm /usr/local/bin/ollama
   rm -rf ~/"Library/Application Support/Ollama"
   rm -rf ~/"Library/Saved Application State/com.electron.ollama.savedState"
   rm -rf ~/Library/Caches/com.electron.ollama ~/Library/Caches/ollama ~/Library/WebKit/com.electron.ollama
   rm -rf ~/.ollama
   ```

3. Drag Tailscale from Applications to the Trash and confirm removing its system extension. If **System Settings > Network > VPN** still lists Tailscale, click the **i** next to it and **Remove Configuration**.

## If something does not work

- **`command not found: ollama`:** quit and reopen Ollama, accept the command line tool, and open a new Terminal window.
- **An `ollama` command cannot connect:** put `OLLAMA_HOST=100.x.y.z:11434` in front, as above.
- **`curl` says it cannot connect:** check Tailscale is connected and the address matches the menu bar, then repeat step 4.
- **`curl` works but I cannot reach you:** check the Mac is awake. If macOS asks whether Ollama may accept incoming connections, click **Allow**.
- **Anything else:** send me a screenshot.
