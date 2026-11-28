"""Download open-source handwriting fonts used ONLY to generate AI training data.

All fonts come from the official Google Fonts repository (github.com/google/fonts) and are
licensed under the SIL Open Font License 1.1. They are not shipped with the app.

    python tools/get_fonts.py          # -> tools/fonts/*.ttf  (~3.3 MB, gitignored)
"""
from __future__ import annotations

import os
import urllib.request

BASE = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
FONTS = {
    # Latin + Cyrillic handwriting
    "caveat/Caveat%5Bwght%5D.ttf": "Caveat.ttf",
    "badscript/BadScript-Regular.ttf": "BadScript-Regular.ttf",
    "marckscript/MarckScript-Regular.ttf": "MarckScript-Regular.ttf",
    "neucha/Neucha.ttf": "Neucha.ttf",
    "pangolin/Pangolin-Regular.ttf": "Pangolin-Regular.ttf",
    "comforter/Comforter-Regular.ttf": "Comforter-Regular.ttf",
    # Latin handwriting
    "indieflower/IndieFlower-Regular.ttf": "IndieFlower-Regular.ttf",
    "patrickhand/PatrickHand-Regular.ttf": "PatrickHand-Regular.ttf",
    "gochihand/GochiHand-Regular.ttf": "GochiHand-Regular.ttf",
    "reeniebeanie/ReenieBeanie.ttf": "ReenieBeanie.ttf",
    "nothingyoucoulddo/NothingYouCouldDo.ttf": "NothingYouCouldDo.ttf",
    "kalam/Kalam-Light.ttf": "Kalam-Light.ttf",
    "shadowsintolight/ShadowsIntoLight.ttf": "ShadowsIntoLight.ttf",
    "dancingscript/DancingScript%5Bwght%5D.ttf": "DancingScript.ttf",
    "coveredbyyourgrace/CoveredByYourGrace.ttf": "CoveredByYourGrace.ttf",
    "cedarvillecursive/Cedarville-Cursive.ttf": "Cedarville-Cursive.ttf",
    "zeyada/Zeyada.ttf": "Zeyada.ttf",
    "architectsdaughter/ArchitectsDaughter-Regular.ttf": "ArchitectsDaughter-Regular.ttf",
    "annieuseyourtelescope/AnnieUseYourTelescope-Regular.ttf": "AnnieUseYourTelescope-Regular.ttf",
}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")


def main():
    os.makedirs(OUT, exist_ok=True)
    total = 0
    for src, name in FONTS.items():
        dst = os.path.join(OUT, name)
        if not os.path.exists(dst):
            req = urllib.request.Request(BASE + src, headers={"User-Agent": "SchoolScanner-build"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as fh:
                fh.write(r.read())
        total += os.path.getsize(dst)
        print(f"{name:40s} {os.path.getsize(dst) / 1024:7.0f} KB")
    print(f"{len(FONTS)} fonts, {total / 1024 / 1024:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
