# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Anakeyn – Pierre Rouarch
"""
Traduit un fichier breton ligne à ligne avec un modèle m2m100 de Hugging Face
(Grobol ou Kellag), en gardant exactement une traduction par ligne.

    python3 traduire_m2m100.py lgrobol/m2m100_418M_br_fr    kenstur_br.txt grobol.txt
    python3 traduire_m2m100.py amurienne/kellag-m2m100      kenstur_br.txt kellag.txt

À lancer dans l'environnement où transformers et torch sont installés
(par exemple ~/venv-grobol). Décodage déterministe : faisceau de 5, sans tirage.
"""

import sys
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    modele, entree, sortie = sys.argv[1:]
    with open(entree, encoding="utf-8") as f:
        lignes = [l.rstrip("\n") for l in f]
    tok = AutoTokenizer.from_pretrained(modele)
    mod = AutoModelForSeq2SeqLM.from_pretrained(modele)
    # la carte n'est utilisée que si ce PyTorch a été compilé pour elle
    # (une GTX 1050 Ti, sm_61, n'est plus prise en charge par les versions récentes)
    appareil = "cpu"
    if torch.cuda.is_available():
        majeur, mineur = torch.cuda.get_device_capability(0)
        if f"sm_{majeur}{mineur}" in torch.cuda.get_arch_list():
            appareil = "cuda"
    print(f"Calcul sur : {appareil}", file=sys.stderr)
    mod.to(appareil).eval()
    tok.src_lang = "br"
    debut_fr = tok.get_lang_id("fr")
    t0 = time.monotonic()
    traductions = []
    for i in range(0, len(lignes), 8):
        lot = lignes[i:i + 8]
        entrees = tok(lot, return_tensors="pt", padding=True, truncation=True,
                      max_length=256).to(appareil)
        with torch.no_grad():
            sorties = mod.generate(**entrees, forced_bos_token_id=debut_fr,
                                   num_beams=5, do_sample=False, max_new_tokens=256)
        traductions += [" ".join(t.split())
                        for t in tok.batch_decode(sorties, skip_special_tokens=True)]
        print(f"\r{len(traductions)}/{len(lignes)}", end="", file=sys.stderr, flush=True)
    assert len(traductions) == len(lignes)
    with open(sortie, "w", encoding="utf-8") as f:
        f.write("\n".join(traductions) + "\n")
    print(f"\n{len(lignes)} lignes en {time.monotonic() - t0:.0f} s → {sortie}", file=sys.stderr)


if __name__ == "__main__":
    main()
