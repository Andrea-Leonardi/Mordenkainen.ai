"""Character sheet field definitions and defaults."""

FIELDS = {}


def add(group, entries):
    for key, label, default in entries:
        FIELDS[key] = {"label": label, "group": group, "default": default}


add("Identity", [
    ("name", "Character name", ""), ("player", "Player", ""), ("class_name", "Class", ""),
    ("subclass", "Subclass", ""), ("level", "Level", 1), ("ancestry", "Ancestry / species", ""),
    ("background", "Background", ""), ("alignment", "Alignment", ""), ("experience", "Experience", 0),
    ("inspiration", "Inspiration", ""), ("age", "Age", ""), ("eyes", "Eyes", ""), ("skin", "Skin", ""),
    ("hair", "Hair", ""), ("height", "Height", ""), ("weight", "Weight", ""), ("appearance", "Appearance", ""),
])
add("Combat", [
    ("armor_class", "Armor Class (AC)", 10), ("initiative", "Initiative", 0), ("speed", "Speed", ""),
    ("hp", "Current HP", 1), ("max_hp", "Maximum HP", 1), ("temp_hp", "Temporary HP", 0),
    ("hit_dice_total", "Total hit dice", ""), ("hit_dice_current", "Available hit dice", ""),
    ("death_success", "Death save successes", 0), ("death_failure", "Death save failures", 0),
    ("attacks", "Attacks", ""), ("combat_notes", "Combat notes", ""), ("conditions", "Conditions", ""),
])
add("Ability scores and saving throws", [
    ("strength", "Strength", 10), ("dexterity", "Dexterity", 10), ("constitution", "Constitution", 10),
    ("intelligence", "Intelligence", 10), ("wisdom", "Wisdom", 10), ("charisma", "Charisma", 10),
    ("proficiency_bonus", "Proficiency bonus", 2), ("save_proficiencies", "Saving throw proficiencies", ""),
    ("saving_throw_notes", "Saving throw notes", ""), ("passive_perception", "Passive perception", 10),
])
SKILLS = [
    ("acrobatics", "Acrobatics"), ("animal_handling", "Animal Handling"), ("arcana", "Arcana"),
    ("athletics", "Athletics"), ("stealth", "Stealth"), ("investigation", "Investigation"),
    ("deception", "Deception"), ("intimidation", "Intimidation"), ("performance", "Performance"),
    ("insight", "Insight"), ("medicine", "Medicine"), ("nature", "Nature"),
    ("perception", "Perception"), ("persuasion", "Persuasion"), ("sleight_of_hand", "Sleight of Hand"),
    ("religion", "Religion"), ("survival", "Survival"), ("history", "History"),
]
add("Skills", [(key, label, 0) for key, label in SKILLS] + [("skill_proficiencies", "Skill proficiencies", "")])
add("Equipment and proficiencies", [
    ("equipment", "Equipment", ""), ("treasure", "Treasure", ""),
    ("copper", "Copper pieces", 0), ("silver", "Silver pieces", 0), ("electrum", "Electrum pieces", 0),
    ("gold", "Gold pieces", 0), ("platinum", "Platinum pieces", 0),
    ("languages", "Languages", ""), ("weapon_proficiencies", "Weapon proficiencies", ""),
    ("armor_proficiencies", "Armor proficiencies", ""), ("tools", "Tools", ""),
])
add("Spells", [
    ("spellcasting_ability", "Spellcasting ability", ""), ("spell_dc", "Spell save DC", 0),
    ("spell_attack", "Spell attack bonus", 0), ("cantrips", "Cantrips", ""),
    ("known_spells", "Spellbook / known spells", ""), ("prepared_spells", "Prepared spells", ""),
    ("rituals", "Rituals", ""), ("spell_notes", "Spellcasting notes", ""), ("concentration", "Active concentration", ""),
])
for spell_level in range(1, 10):
    add("Spell slots", [
        (f"slots_{spell_level}_total", f"Level {spell_level} slots total", 0),
        (f"slots_{spell_level}_used", f"Level {spell_level} slots used", 0),
    ])
add("Features and backstory", [
    ("features", "Features and traits", ""), ("feats", "Feats", ""), ("portent", "Portent tracker", ""),
    ("familiar", "Familiar", ""), ("personality", "Personality traits", ""), ("ideals", "Ideals", ""),
    ("bonds", "Bonds", ""), ("flaws", "Flaws", ""), ("backstory", "History", ""),
    ("allies", "Allies and organizations", ""), ("symbol", "Symbol", ""), ("notes", "Notes", ""),
])

CORE = ("name", "level", "constitution", "hp", "max_hp", "temp_hp")
ABILITY_FIELDS = {"strength", "dexterity", "constitution", "intelligence", "wisdom", "charisma"}
SLOT_LIMITS = [(f"slots_{i}_used", f"slots_{i}_total") for i in range(1, 10)]

add("Spells", [("grimoire_summary", "Quick spellbook notes", "")])
