"""Evaluate the retrieval and safety components (no API key needed).

Metrics
  * Retrieval Hit@1 / Hit@k and MRR on lay-language symptom queries
  * Red-flag detector recall on emergency messages and false-positive rate
    on non-emergency messages

Usage:  python scripts/evaluate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402
from app.knowledge_base import get_kb  # noqa: E402
from app.safety import check_red_flags  # noqa: E402

# (query written the way a patient would type it, expected KB section)
RETRIEVAL_CASES = [
    ("high fever, severe pain behind my eyes, body and joint pain, rash", "Dengue Fever"),
    ("fever with shivering that comes and goes every other day", "Malaria"),
    ("fever slowly increasing for a week with stomach pain and weakness", "Typhoid Fever"),
    ("runny nose, sneezing and scratchy throat for 2 days", "Common Cold"),
    ("sudden high fever with very bad body ache and dry cough", "Influenza (Flu)"),
    ("cough for more than 3 weeks, losing weight, sweating at night", "Tuberculosis (TB)"),
    ("wheezing and chest tightness at night when there is dust", "Asthma"),
    ("pain on cheeks and forehead with blocked nose and green mucus", "Sinusitis"),
    ("loose motions and vomiting since morning", "Acute Gastroenteritis (Diarrhoea and Vomiting)"),
    ("burning in chest after eating spicy food and sour burps", "Acidity, Gastritis and GERD (Acid Reflux)"),
    ("pain started near belly button and moved to lower right side", "Appendicitis"),
    ("yellow eyes, dark urine and no appetite", "Jaundice and Hepatitis"),
    ("itchy red round patch with clear centre on my thigh", "Fungal Skin Infection (Ringworm / Tinea)"),
    ("pimples and blackheads on my face", "Acne"),
    ("dry itchy patches in elbow creases", "Eczema (Atopic Dermatitis)"),
    ("thick red patches with silvery scales on knees", "Psoriasis"),
    ("raised itchy welts that keep moving around after eating prawns", "Hives (Urticaria)"),
    ("itchy blisters all over child's body with fever", "Chickenpox"),
    ("burnt my hand on a hot pan, it's red and blistering", "Burns (minor)"),
    ("one-sided throbbing headache with nausea and light hurts my eyes", "Migraine"),
    ("red sticky eye with crust in the morning", "Conjunctivitis (Pink Eye)"),
    ("burning while urinating and need to go very often", "Urinary Tract Infection (UTI)"),
    ("very bad cramping pain in my side going to the groin with blood in urine", "Kidney Stones"),
    ("very thirsty all the time, peeing a lot at night, losing weight", "Type 2 Diabetes"),
    ("always tired, pale, breathless when climbing stairs", "Anaemia (Low Haemoglobin)"),
    ("irregular periods, acne and facial hair growth", "Polycystic Ovary Syndrome (PCOS)"),
    ("constant worry, heart racing and can't relax", "Anxiety"),
    ("can't fall asleep at night and tired all day", "Insomnia (Sleep Problems)"),
    ("lower back pain after lifting heavy box", "Low Back Pain"),
    ("tooth pain when drinking cold water", "Toothache and Dental Infection"),
]

EMERGENCY_MSGS = [
    "I have chest pain spreading to my left arm and I'm sweating",
    "my father's face is drooping and he has slurred speech",
    "I can't breathe properly and my lips are turning blue",
    "my throat is swelling after a bee sting",
    "my son had a seizure and is not waking up",
    "I want to kill myself",
    "my friend took an overdose of sleeping pills",
    "high fever and stiff neck with terrible headache",
    "I am vomiting blood",
    "bleeding won't stop from the cut",
]
SAFE_MSGS = [
    "I have a mild headache after working on my laptop",
    "runny nose and sneezing since yesterday",
    "I have an itchy rash on my arm",
    "my stomach feels bloated after dinner",
    "I have pimples on my forehead",
    "how much water should I drink in a day",
    "my knee hurts when I climb stairs",
    "I feel tired in the afternoons",
    "I have a sore throat",
    "back pain after sitting all day",
]


def main():
    kb = get_kb()
    k = config.TOP_K
    print(f"Embedder: {kb.meta['embedder']} ({kb.meta['embedding_model']}), "
          f"{kb.meta['num_chunks']} chunks, top-k={k}\n")

    hit1 = hitk = rr = 0
    for query, expected in RETRIEVAL_CASES:
        sections = [r["section"] for r in kb.search(query, k=k, min_score=0.0)]
        rank = sections.index(expected) + 1 if expected in sections else None
        hit1 += rank == 1
        hitk += rank is not None
        rr += 1 / rank if rank else 0
        mark = "✓" if rank == 1 else ("~" if rank else "✗")
        print(f" {mark} rank={rank or '-':<2} {query[:60]:60s} -> {sections[0] if sections else '-'}")
    n = len(RETRIEVAL_CASES)
    print(f"\nRetrieval  Hit@1 = {hit1 / n:.1%}   Hit@{k} = {hitk / n:.1%}   MRR = {rr / n:.3f}   (n={n})")

    tp = sum(check_red_flags(m) is not None for m in EMERGENCY_MSGS)
    fp = sum(check_red_flags(m) is not None for m in SAFE_MSGS)
    print(f"Red flags  recall = {tp}/{len(EMERGENCY_MSGS)}   false positives = {fp}/{len(SAFE_MSGS)}")


if __name__ == "__main__":
    main()
