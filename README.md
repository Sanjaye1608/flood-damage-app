# FloodWatch — image and X post flood severity demo

FloodWatch accepts one image and a disaster post, then returns a three class estimate: `No damage`, `Mild`, or `Severe`. It searches a local labeled post dataset or accepts text pasted into the app. No X Bearer Token is used.

## Run locally

Open terminals in this project folder (`flood-damage-app`). The API and Expo app run in separate terminals.

### Backend API — Terminal 1

Create and activate a Python environment, install the API dependencies, and start Flask:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python backend_flask.py
```

Backend API: `http://127.0.0.1:5000`  
Health check: `http://127.0.0.1:5000/health`

### Mobile app — Terminal 2

```powershell
npm install
npx expo start
```

Use the QR code with Expo Go, or press `a` in this terminal to open a connected Android emulator. To launch the emulator from the command line, use `npx expo start --android`. Expo prints the app URL in the terminal; web runs at the URL it reports when started with `npx expo start --web`.

### Android device or emulator

This project uses Expo, so use Expo commands rather than `npx react-native start` or `npx react-native run-android`.

- **Android emulator:** `http://10.0.2.2:5000` is used to reach the backend on your computer. Start the backend, then run `npx expo start --android`.
- **Physical Android phone:** connect the phone and computer to the same Wi-Fi. Set `EXPO_PUBLIC_API_URL=http://YOUR_COMPUTER_LAN_IP:5000` in `.env`, restart Expo, then scan the QR code with Expo Go.
- **Web:** the API uses `http://127.0.0.1:5000`; run `npx expo start --web` and open the URL printed by Expo.

## Model and dataset

The local model was trained on 900 real image/post pairs from the [QCRI CrisisMMD v2.0 damage subset](https://huggingface.co/datasets/QCRI/CrisisMMD), with 300 examples per severity class. Its license is CC BY-NC-SA 4.0; use this sample for non-commercial research and education under that license. To fetch this sample in a fresh checkout, run:

```powershell
python fetch_crisismmd.py . --per-class 300
```

The model weights and metadata are in `models/`. The downloaded image sample and manifest are kept out of Git because they add over 100 MB; run the command above to recreate them.

**Domain limitation:** CrisisMMD images are disaster photographs attached to social posts. They are not satellite imagery. The baseline uses both the uploaded image and post text, but it has not been trained or validated on satellite scenes. Its satellite-image result is a prototype only, not a reliable operational severity assessment. Replace it with paired, labeled satellite images and matching posts before relying on satellite predictions.

To retrain the included baseline after changing the manifest or sample:

```powershell
pip install -r requirements-train.txt
python fetch_crisismmd.py . --per-class 300
python multimodal.py
```

The manifest must contain `image_path,tweet_text,label` columns, with image paths relative to the project and labels `No damage`, `Mild`, or `Severe`. The trainer splits examples into training and held-out validation sets and stores the model and metadata in `models/`.

## Local post search

`POST /tweets/search` searches the 900 posts in `data/multimodal_manifest.csv`. It works offline and does not call X. Search by event names or words in the saved post text, such as `flood`, `hurricane`, or `damage`. If there is no match, paste a post manually.

## API routes

- `GET /health` — API, model, and local dataset status.
- `POST /tweets/search` — matching posts from the local labeled dataset.
- `POST /predict` — one image plus the selected post text.
