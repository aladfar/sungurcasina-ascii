# Sungurcasına · ASCII Code Art

A curated collection of generative **ASCII & dot-matrix code-driven visual artworks** written in Python.  
Every piece is rendered programmatically in a 9:16 split-screen format (top: animated canvas, bottom: scene-synced live scrolling source code).

**Tech Stack:** Python · NumPy · Pillow · FFmpeg

---

## Works

| # | Work | Year | Description | Code |
| :---: | :--- | :---: | :--- | :--- |
| 1 | [**Creation Hands**](CREATION-HANDS/) | 2026 | Split-screen ASCII supernova & disintegration inspired by *The Creation of Adam* (70-char / 2x4 Braille, RGB, Gaussian bloom) | [CREATION-HANDS/creation_hands.py](CREATION-HANDS/creation_hands.py) |
| 2 | [**Musashi — Stance Water**](MUSASHI-WATER-SLASH/) | 2026 | *Vagabond*-inspired rainy night katana water-slash (dots LED matrix, rigid sword rotation, close-up face focus, chaotic droplet physics & scene-synced code jumps) | [MUSASHI-WATER-SLASH/musashi_slash.py](MUSASHI-WATER-SLASH/musashi_slash.py) |

---

## Repository Structure

Each artwork lives in its own self-contained directory with its own README.md, equirements.txt, LICENSE.txt, and assets:

``text
.
├── CREATION-HANDS/
│   ├── assets/
│   ├── images/
│   ├── creation_hands.py
│   ├── README.md
│   ├── requirements.txt
│   └── LICENSE.txt
├── MUSASHI-WATER-SLASH/
│   ├── assets/
│   ├── images/
│   ├── musashi_slash.py
│   ├── musashi_audio.py
│   ├── ascii_animator.py
│   ├── README.md
│   ├── requirements.txt
│   └── LICENSE.txt
├── LICENSE.txt
└── README.md
``

---

## Usage & Copyright

All artworks and code in this repository are **© 2026 Enis Sungur (Sungurcasına)**.

- **Allowed:** Studying, running, and learning from the code for personal, non-commercial use.
- **Not Allowed:** Copying or reposting as your own work, selling or commercial use, or training AI models on these works.
- **Credit Required:** If you share any output or inspiration, please credit **@sungurcasina** and link back to this repository (https://github.com/aladfar/sungurcasina-ascii).

See [LICENSE.txt](LICENSE.txt) for full terms.