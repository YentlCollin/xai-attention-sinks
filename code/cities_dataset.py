"""
Build a 'cities' probing dataset modelled after Marks & Tegmark (2024).

Each prompt has the form:

    The city of Tokyo is in Japan. This statement is: TRUE.
    The city of Hanoi is in Poland. This statement is: FALSE.
    The city of <CITY> is in <COUNTRY>. This statement is:

The label of the final period is 1 iff the last (CITY, COUNTRY) pair is
factually correct.  Because the list of true (city, country) pairs is
hand-curated we do NOT need to hit the network for GeoNames -- which keeps
the script reproducible and offline.

Authors: Yentl Collin & Clement Dureuil.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


# A moderate, diverse list of verified (city, country) pairs.
TRUE_PAIRS: List[Tuple[str, str]] = [
    ("Tokyo", "Japan"), ("Paris", "France"), ("Berlin", "Germany"),
    ("Madrid", "Spain"), ("Rome", "Italy"), ("London", "England"),
    ("Moscow", "Russia"), ("Beijing", "China"), ("Seoul", "South Korea"),
    ("Bangkok", "Thailand"), ("Jakarta", "Indonesia"),
    ("Cairo", "Egypt"), ("Nairobi", "Kenya"), ("Lagos", "Nigeria"),
    ("Sydney", "Australia"), ("Auckland", "New Zealand"),
    ("Toronto", "Canada"), ("Ottawa", "Canada"),
    ("Mexico City", "Mexico"), ("Lima", "Peru"),
    ("Santiago", "Chile"), ("Buenos Aires", "Argentina"),
    ("Rio de Janeiro", "Brazil"), ("Caracas", "Venezuela"),
    ("Havana", "Cuba"), ("Kingston", "Jamaica"),
    ("Oslo", "Norway"), ("Stockholm", "Sweden"),
    ("Helsinki", "Finland"), ("Copenhagen", "Denmark"),
    ("Dublin", "Ireland"), ("Lisbon", "Portugal"),
    ("Athens", "Greece"), ("Vienna", "Austria"),
    ("Prague", "Czechia"), ("Warsaw", "Poland"),
    ("Budapest", "Hungary"), ("Zagreb", "Croatia"),
    ("Sofia", "Bulgaria"), ("Bucharest", "Romania"),
    ("Amsterdam", "Netherlands"), ("Brussels", "Belgium"),
    ("Bern", "Switzerland"), ("Kiev", "Ukraine"),
    ("Minsk", "Belarus"), ("Riga", "Latvia"),
    ("Tallinn", "Estonia"), ("Vilnius", "Lithuania"),
    ("Reykjavik", "Iceland"), ("Ankara", "Turkey"),
    ("Tehran", "Iran"), ("Baghdad", "Iraq"),
    ("Damascus", "Syria"), ("Beirut", "Lebanon"),
    ("Amman", "Jordan"), ("Riyadh", "Saudi Arabia"),
    ("Doha", "Qatar"), ("Muscat", "Oman"),
    ("Kabul", "Afghanistan"), ("Islamabad", "Pakistan"),
    ("Delhi", "India"), ("Dhaka", "Bangladesh"),
    ("Kathmandu", "Nepal"), ("Colombo", "Sri Lanka"),
    ("Hanoi", "Vietnam"), ("Manila", "Philippines"),
    ("Singapore", "Singapore"), ("Kuala Lumpur", "Malaysia"),
    ("Ulaanbaatar", "Mongolia"), ("Pyongyang", "North Korea"),
    ("Addis Ababa", "Ethiopia"), ("Accra", "Ghana"),
    ("Dakar", "Senegal"), ("Algiers", "Algeria"),
    ("Tunis", "Tunisia"), ("Rabat", "Morocco"),
    ("Tripoli", "Libya"), ("Khartoum", "Sudan"),
    ("Kinshasa", "Democratic Republic of the Congo"),
    ("Johannesburg", "South Africa"), ("Cape Town", "South Africa"),
    ("Luanda", "Angola"), ("Harare", "Zimbabwe"),
    ("Maputo", "Mozambique"), ("Kampala", "Uganda"),
    ("Washington", "United States"), ("New York", "United States"),
    ("Los Angeles", "United States"), ("Chicago", "United States"),
    ("Boston", "United States"), ("Miami", "United States"),
    ("Seattle", "United States"), ("Denver", "United States"),
    ("Montreal", "Canada"), ("Vancouver", "Canada"),
    ("Quebec", "Canada"), ("Calgary", "Canada"),
    ("Barcelona", "Spain"), ("Valencia", "Spain"),
    ("Seville", "Spain"), ("Munich", "Germany"),
    ("Hamburg", "Germany"), ("Frankfurt", "Germany"),
    ("Marseille", "France"), ("Lyon", "France"),
    ("Nice", "France"), ("Milan", "Italy"),
    ("Naples", "Italy"), ("Florence", "Italy"),
    ("Venice", "Italy"), ("Turin", "Italy"),
    ("Osaka", "Japan"), ("Kyoto", "Japan"),
    ("Shanghai", "China"), ("Guangzhou", "China"),
    ("Chengdu", "China"), ("Shenzhen", "China"),
]


@dataclass
class CitiesPrompt:
    text: str
    label: int
    city: str
    country: str


def sample_false_pair(rng: random.Random) -> Tuple[str, str]:
    """Sample an incorrect (city, country) pair."""
    while True:
        c1 = rng.choice(TRUE_PAIRS)
        c2 = rng.choice(TRUE_PAIRS)
        if c1[1] != c2[1]:
            return (c1[0], c2[1])


def build_prompts(
    n: int = 600,
    n_context: int = 2,
    seed: int = 0,
) -> List[CitiesPrompt]:
    """
    Build ``n`` prompts, each terminated by the target token.  Half of the
    prompts have a TRUE final statement, half FALSE.
    """
    rng = random.Random(seed)
    prompts = []

    def format_prompt(pair: Tuple[str, str], label: int) -> str:
        label_text = "TRUE" if label == 1 else "FALSE"
        return (f"The city of {pair[0]} is in {pair[1]}.\n"
                f"This statement is: {label_text}.")

    for i in range(n):
        label = i % 2                    # alternate TRUE / FALSE
        # context examples
        ctx_lines = []
        for _ in range(n_context):
            clabel = rng.randint(0, 1)
            if clabel == 1:
                pair = rng.choice(TRUE_PAIRS)
            else:
                pair = sample_false_pair(rng)
            ctx_lines.append(format_prompt(pair, clabel))
        # target
        if label == 1:
            tgt_pair = rng.choice(TRUE_PAIRS)
        else:
            tgt_pair = sample_false_pair(rng)
        target_text = (
            f"The city of {tgt_pair[0]} is in {tgt_pair[1]}.\n"
            f"This statement is:"
        )
        full = "\n".join(ctx_lines + [target_text])
        prompts.append(
            CitiesPrompt(
                text=full,
                label=label,
                city=tgt_pair[0],
                country=tgt_pair[1],
            )
        )
    return prompts


if __name__ == "__main__":
    prompts = build_prompts(n=6, seed=0)
    for p in prompts:
        print("---")
        print(p.text)
        print(f"label={p.label}  ({p.city}, {p.country})")
