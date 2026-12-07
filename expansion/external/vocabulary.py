"""Render a static participant-disjoint action vocabulary as short reminders."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACTION = {
    "add_saltnpepper":"Season the eggs with salt and pepper.",
    "add_teabag":"Put the tea bag in the cup.",
    "crack_egg":"Crack the egg.",
    "cut_bun":"Cut the bread roll open.",
    "cut_fruit":"Cut the fruit into pieces.",
    "cut_orange":"Cut the orange in half.",
    "fry_egg":"Fry the egg in the pan.",
    "fry_pancake":"Cook the pancake in the pan.",
    "peel_fruit":"Peel the fruit.",
    "pour_cereals":"Pour cereal into the bowl.",
    "pour_coffee":"Pour the coffee into the cup.",
    "pour_dough2pan":"Pour the batter into the pan.",
    "pour_egg2pan":"Pour the beaten egg into the pan.",
    "pour_juice":"Pour the juice into the glass.",
    "pour_milk":"Pour in the milk.",
    "pour_oil":"Pour oil into the pan.",
    "pour_sugar":"Pour sugar into the cup.",
    "pour_water":"Pour water into the cup.",
    "put_bunTogether":"Close the bread roll around its filling.",
    "put_egg2plate":"Transfer the cooked egg to the plate.",
    "put_fruit2bowl":"Put the fruit into the bowl.",
    "put_toppingOnTop":"Place the filling on the bread.",
    "smear_butter":"Spread butter on the bread.",
    "spoon_flour":"Spoon flour into the mixing bowl.",
    "spoon_powder":"Spoon the chocolate powder into the cup.",
    "squeeze_orange":"Squeeze the orange.",
    "stir_cereals":"Stir the cereal in the bowl.",
    "stir_dough":"Mix the pancake batter.",
    "stir_egg":"Beat the egg.",
    "stir_fruit":"Mix the fruit in the bowl.",
    "stir_milk":"Stir the chocolate milk.",
    "stirfry_egg":"Stir the egg as it cooks.",
    "take_bowl":"Pick up the bowl.",
    "take_butter":"Pick up the butter.",
    "take_cup":"Pick up the cup.",
    "take_knife":"Pick up the kitchen knife.",
    "take_plate":"Pick up the plate.",
    "take_squeezer":"Pick up the citrus juicer.",
    "take_topping":"Pick up the sandwich filling.",
}
def main():
    reference=json.loads((HERE/"sources/vocabulary_reference.json").read_text())
    menus={}
    for key, codes in reference.items():
        participant,recipe=key.split("/")
        assert participant in {"P03","P05"}
        menus.setdefault(recipe,set()).update(codes)
    assert set().union(*menus.values()) == set(ACTION)
    output={}
    for recipe, codes in sorted(menus.items()):
        # Fixed before the controller executes, without using action frequencies or sequence positions.
        order=sorted(codes,key=lambda x:hashlib.sha256(("Breakfast-menu-v1|"+recipe+"|"+x).encode()).digest())
        output[recipe]=[ACTION[x] for x in order]
    data=json.dumps(output,indent=2,sort_keys=True)+"\n"
    target=HERE/"vocabulary.json"
    if target.exists() and target.read_text()!=data:
        raise ValueError("Cannot overwrite committed vocabulary")
    target.write_text(data)
    (HERE/"vocabulary.sha256").write_text(hashlib.sha256(target.read_bytes()).hexdigest()+"  vocabulary.json\n")


if __name__=="__main__":
    main()
