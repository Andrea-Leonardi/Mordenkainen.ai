"""Render live character values on the artwork of the supplied sheet."""
import json
from functools import lru_cache

from character_fields import SKILLS

INK = (0.10, 0.12, 0.15)
ABILITIES = ("strength", "dexterity", "constitution", "intelligence", "wisdom", "charisma")
ABILITY_NAMES = ("Strength", "Dexterity", "Constitution", "Intelligence", "Wisdom", "Charisma")
ABILITY_NAMES_IT = ("Forza", "Destrezza", "Costituzione", "Intelligenza", "Saggezza", "Carisma")
SKILL_LABELS_IT = {
    "acrobatics": "Acrobazia", "animal_handling": "Addestrare Animali", "arcana": "Arcano",
    "athletics": "Atletica", "stealth": "Furtività", "investigation": "Indagare",
    "deception": "Inganno", "intimidation": "Intimidire", "performance": "Intrattenere",
    "insight": "Intuizione", "medicine": "Medicina", "nature": "Natura",
    "perception": "Percezione", "persuasion": "Persuasione", "sleight_of_hand": "Rapidità di Mano",
    "religion": "Religione", "survival": "Sopravvivenza", "history": "Storia",
}


def signed(value):
    return f"{value:+d}"


def draw(page, box, value, size=10, *, center=False, bold=False):
    if value == "":
        return
    value = str(value).replace("’", "'").replace("·", " / ").replace("–", "-").replace("—", "-")
    value = value.encode("cp1252", "replace").decode("cp1252")
    font = "hebo" if bold else "helv"
    for point_size in range(size, 5, -1):
        if page.insert_textbox(box, value, fontsize=point_size, fontname=font,
                               color=INK, align=int(center), lineheight=1.12) >= 0:
            return
    limit = max(1, int((box[2] - box[0]) / 3.2))
    page.insert_textbox(box, " ".join(value.split())[:limit - 3] + "...",
                        fontsize=6, fontname=font, color=INK, align=int(center))


def class_text(f):
    return " ".join((f["class_name"], str(f["level"]), f"({f['subclass']})" if f["subclass"] else "")).strip()


def skill_mark(page, point, enabled):
    if enabled:
        page.draw_circle(point, 2.4, color=INK, fill=INK, width=0.25)


def first(page, f):
    draw(page, (62, 52, 244, 82), f["name"], 18, bold=True)
    identity = [
        ((264, 43, 372, 57), class_text(f)), ((376, 43, 471, 57), f["background"]),
        ((474, 43, 565, 57), f["player"]), ((264, 69, 371, 83), f["ancestry"]),
        ((376, 69, 470, 83), f["alignment"]), ((474, 69, 565, 83), f["experience"] or ""),
    ]
    for box, value in identity:
        draw(page, box, value, 10)
    for i, key in enumerate(ABILITIES):
        top = 149.9 + 71.6 * i
        draw(page, (22, top, 78, top + 28), f[key], 19, center=True, bold=True)
        draw(page, (34, top + 30, 66, top + 45), signed((f[key] - 10) // 2), 10, center=True, bold=True)
        save_y = 196.5 + 13.5 * i
        saves_low = f["save_proficiencies"].casefold()
        proficient = ABILITY_NAMES[i].casefold() in saves_low or ABILITY_NAMES_IT[i].casefold() in saves_low
        saving_throw = (f[key] - 10) // 2 + (f["proficiency_bonus"] if proficient else 0)
        draw(page, (102, save_y, 120, save_y + 13), signed(saving_throw), 9, center=True)
        skill_mark(page, (96, save_y + 6), proficient)
    skills_low = f["skill_proficiencies"].casefold()
    for i, (key, label) in enumerate(SKILLS):
        top = 311.5 + 13.5 * i
        draw(page, (102, top, 121, top + 13), signed(f[key]), 9, center=True)
        it_label = SKILL_LABELS_IT.get(key, "")
        skill_mark(page, (96, top + 6), label.casefold() in skills_low or (it_label and it_label.casefold() in skills_low))
    for box, value, size in [
        ((217, 129, 263, 156), f["armor_class"], 18),
        ((272, 131, 322, 158), signed(f["initiative"]), 16),
        ((328, 131, 378, 160), f["speed"], 15),
        ((314, 187, 366, 202), f["max_hp"], 11),
        ((229, 200, 370, 234), f["hp"], 20),
        ((229, 259, 370, 289), f["temp_hp"], 18),
        ((83, 160, 119, 181), signed(f["proficiency_bonus"]), 13),
        ((22, 581, 52, 605), f["passive_perception"], 13),
        ((90, 124, 114, 146), f["inspiration"], 10),
        ((246, 309, 285, 324), f["hit_dice_total"], 10),
        ((225, 325, 293, 346), f["hit_dice_current"], 14),
    ]:
        draw(page, box, value, size, center=True, bold=True)
    for i in range(3):
        skill_mark(page, (350.7 + 11.6 * i, 318.8), i < f["death_success"])
        skill_mark(page, (350.7 + 11.6 * i, 334), i < f["death_failure"])
    for i, key in enumerate(("copper", "silver", "electrum", "gold", "platinum")):
        top = 591 + i * 25.9
        draw(page, (222, top, 251, top + 15), f[key] or "", 10, center=True, bold=True)
    draw(page, (26, 614, 188, 748), "\n".join(
        f"{label}\n{f[key]}" for label, key in (
            ("LANGUAGES", "languages"), ("WEAPONS", "weapon_proficiencies"),
            ("TOOLS", "tools"), ("ARMOR", "armor_proficiencies"),
        ) if f[key]
    ), 9)
    draw(page, (261, 581, 385, 749), f["equipment"], 9)
    attacks = "\n".join(filter(None, (f["attacks"], f["combat_notes"], f["conditions"])))
    draw(page, (215, 385, 382, 546), attacks, 9)
    for key, top in (("personality", 129), ("ideals", 197), ("bonds", 253), ("flaws", 308)):
        draw(page, (410, top, 566, top + 49), f[key], 9)
    draw(page, (405, 372, 568, 738), "\n\n".join(filter(None, (
        f["features"], f["feats"], f["spell_notes"], f["saving_throw_notes"],
    ))), 9)


def second(page, f):
    draw(page, (60, 53, 243, 83), f["name"], 18, bold=True)
    for i, key in enumerate(("age", "height", "weight", "eyes", "skin", "hair")):
        x = (254, 367, 463)[i % 3]
        y = 44 if i < 3 else 70
        draw(page, (x, y, x + 94, y + 13), f[key], 10)
    for box, value in [
        ((25, 115, 199, 340), f["appearance"]), ((217, 119, 385, 339), f["allies"]),
        ((420, 160, 542, 279), f["symbol"]), ((25, 366, 197, 743), f["backstory"]),
        ((217, 367, 564, 570), "\n\n".join(filter(None, (f["portent"], f["feats"], f["familiar"],
                                                          f["concentration"], f["notes"])))),
        ((217, 601, 565, 741), f["treasure"]),
    ]:
        draw(page, box, value, 10)


def spell_levels(f):
    levels = {number: [] for number in range(1, 10)}
    prepared = {line.strip().casefold() for line in f["prepared_spells"].splitlines() if line.strip()}
    rituals = {line.strip().casefold() for line in f["rituals"].splitlines() if line.strip()}
    for line in f["known_spells"].splitlines():
        spell = line.strip()
        if not spell:
            continue
        level = 1
        if spell[:2] in {f"{i}:" for i in range(1, 10)}:
            level, spell = int(spell[0]), spell[2:].strip()
        name = spell.casefold()
        levels[level].append((spell + (" (R)" if name in rituals else ""), name in prepared))
    return levels


def third(page, f):
    draw(page, (64, 51, 251, 79), class_text(f), 15, bold=True)
    ability = f["spellcasting_ability"]
    all_abilities = {name.casefold() for name in (*ABILITY_NAMES, *ABILITY_NAMES_IT)}
    if ability.casefold() in all_abilities:
        ability = ability[:3].upper()
    for x, value in ((309, ability), (410, f["spell_dc"]), (513, signed(f["spell_attack"]))):
        draw(page, (x-42, 48, x+42, 77), value, 15, center=True, bold=True)
    draw(page, (26, 165, 190, 258), f["cantrips"], 11)
    draw(page, (26, 262, 193, 277), "(R) = ritual; filled circle = prepared.", 8)
    positions = ((65, 305, 351, 12), (65, 533, 564, 13),
                 (254, 135, 174, 13), (254, 361, 399, 13), (254, 587, 626, 9),
                 (442, 135, 174, 10), (442, 305, 343, 10), (442, 475, 513, 7), (442, 615, 654, 7))
    levels = spell_levels(f)
    for level, (x, slot_y, list_y, capacity) in enumerate(positions, 1):
        total, used = f[f"slots_{level}_total"], f[f"slots_{level}_used"]
        if total or used:
            draw(page, (x-13, slot_y, x+13, slot_y+18), total, 12, center=True, bold=True)
            draw(page, (x+65, slot_y, x+93, slot_y+18), used, 12, center=True)
        for i, (name, prepared) in enumerate(levels[level][:capacity]):
            top = list_y + 14 * i
            skill_mark(page, (x-37, top+6), prepared)
            draw(page, (x-31, top, x+123, top+13), name, 10)


@lru_cache(maxsize=6)
def render_template_page(source, number):
    import pymupdf

    with pymupdf.open(source) as document:
        page = document[number - 1]
        return page.get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7), alpha=False).tobytes("png")


@lru_cache(maxsize=24)
def render_page(source, number, serialized):
    import pymupdf

    fields = json.loads(serialized)
    with pymupdf.open(source) as document:
        page = document[number - 1]
        (first, second, third)[number - 1](page, fields)
        return page.get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7), alpha=False).tobytes("png")
