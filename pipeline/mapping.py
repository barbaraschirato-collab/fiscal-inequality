"""
mapping.py
─────────────────────────────────────────────────────────────────────────────
Eurostat variable mapping: model API call (config.MODEL_MAPPING) + deterministic override rules.

Two layers:
  1. map_to_eurostat()        — LLM call using survey dictionaries
  2. force_obvious_mappings() — mechanical rules that override/supplement the model
                                when a target criterion is present but the model
                                missed the mandatory variable

To update the mapping prompt:       edit MAPPING_PROMPT_TEMPLATE below.
To add a new mandatory variable:    add a block to force_obvious_mappings().
To change the mapping model:        edit config.MODEL_MAPPING.
─────────────────────────────────────────────────────────────────────────────
"""

import re
import json
import anthropic
import tenacity
import pandas as pd

from config import MODEL_MAPPING, REGIONAL_MAPPINGS


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT TEMPLATE
# ─────────────────────────────────────────────────────────────────────────────

MAPPING_PROMPT_TEMPLATE = """
Map this fiscal measure's target population to the correct Eurostat survey
variables, with exact code values from the dictionaries provided above.

TARGET POPULATION DETAILS
─────────────────────────
Summary      : {target_summary}
Age          : {target_age_min} – {target_age_max}
Income       : {target_income_min} – {target_income_max}  ({target_income_type})
Employment   : {target_employment_status}
Household    : {target_household_type}
Sector       : {target_sector}
Geographic   : {target_geographic}
Other        : {target_other_criteria}

MANDATORY MAPPING RULES
───────────────────────
Apply these rules whenever a criterion is present (not NA / null):

  AGE present       → include RB081  (Age, EU-SILC)
  EMPLOYMENT present → include the self-defined economic status variable in
                       force in the survey wave: PL030 (2004-2008),
                       PL031 (2009-2020) or PL032 (2021 onwards).
                       Codes differ across waves: employees are 1|2 in
                       PL030/PL031 and 1 in PL032; retired is 7 in
                       PL030/PL031 and 3 in PL032.
  INCOME present    → include HY020  (Total disposable household income, EU-SILC)
                       value format: "<=X" where X is the income threshold
  SECTOR present    → include PL111  (NACE industry code, EU-SILC or LFS)
  GEOGRAPHIC present → include DB040  (Region NUTS-2, EU-SILC)
  HOUSEHOLD TYPE    → include HB110  (Household type, EU-SILC)

For every variable, scan ALL rows in the dictionary CSV above and return the
EXACT Codes value from the matching row.

Set eurostat_mapping_found = false ONLY if target_population_found was false
(i.e. the measure is genuinely universal with no eligibility criteria at all).

Return ONLY valid JSON:
{{
  "eurostat_mapping_found": true,
  "primary_survey": "<EU_SILC|LFS|HBS|SES|EHIS|ECHP|null>",
  "eurostat_variables": [
    {{
      "survey": "<EU_SILC|LFS|HBS|SES|EHIS|ECHP>",
      "variable_code": "<e.g. PL031 for a 2009-2020 wave>",
      "variable_label": "<e.g. Self-defined current economic status>",
      "variable_value": "<EXACT CODE FROM DICTIONARY>",
      "value_label": "<what this value means>",
      "confidence": "<high|medium|low>",
      "rationale": "<one sentence>"
    }}
  ],
  "secondary_surveys": [],
  "filter_conditions_combined": "<e.g. RB081 < 30 AND PL031 = 1 (2009-2020 wave) or null>"
}}
"""


# ─────────────────────────────────────────────────────────────────────────────
# RETRY WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

def _is_retryable(exc) -> bool:
    if isinstance(exc, anthropic.RateLimitError) or (isinstance(exc, anthropic.APIStatusError) and exc.status_code == 529):
        return True
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500:
        return True
    if isinstance(exc, anthropic.APIConnectionError):
        return True
    return False


_retry = tenacity.retry(
    retry=tenacity.retry_if_exception(_is_retryable),
    wait=tenacity.wait_exponential(multiplier=2, min=10, max=300),
    stop=tenacity.stop_after_attempt(8),
    before_sleep=lambda rs: print(
        f"    ⚠  Mapping retry {rs.attempt_number}/4 — "
        f"{rs.outcome.exception().__class__.__name__}"
    ),
)


@_retry
def _call_api(client: anthropic.Anthropic, messages: list) -> anthropic.types.Message:
    return client.messages.create(
        model=MODEL_MAPPING,
        max_tokens=1_000,
        messages=messages,
    )


# ─────────────────────────────────────────────────────────────────────────────
# HAIKU CALL
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# DETERMINISTIC HBS EXPENDITURE MAPPING
# When extraction.py sets target_expenditure_category, we skip the mapping call entirely.
# HBS uses COICOP codes as variable identifiers (02.2=Tobacco, 04.5=Energy etc.)
# ─────────────────────────────────────────────────────────────────────────────

_HBS_COICOP_MAP = {
    # 01 – Food and non-alcoholic beverages
    "01":     ("Total food and non-alcoholic beverages expenditure",   "Food and non-alcoholic beverages"),
    "01.1":   ("Food expenditure",                                     "Food"),
    "01.1.1": ("Bread and cereals expenditure",                        "Bread, rice, pasta, cereals"),
    "01.1.2": ("Meat expenditure",                                     "All types of meat"),
    "01.1.3": ("Fish and seafood expenditure",                         "Fresh, frozen, preserved fish"),
    "01.1.4": ("Milk, cheese and eggs expenditure",                    "Dairy products and eggs"),
    "01.1.5": ("Oils and fats expenditure",                            "Butter, margarine, oils"),
    "01.1.6": ("Fruit expenditure",                                    "Fresh, frozen, dried fruit"),
    "01.1.7": ("Vegetables expenditure",                               "Fresh, frozen, preserved vegetables"),
    "01.1.8": ("Sugar, jam, honey, chocolate and confectionery expenditure", "Sugar, sweets, chocolate"),
    "01.1.9": ("Food products n.e.c. expenditure",                     "Other food products"),
    "01.2":   ("Non-alcoholic beverages expenditure",                  "Coffee, tea, soft drinks, mineral water"),
    # 02 – Alcoholic beverages, tobacco and narcotics
    "02":     ("Total alcoholic beverages and tobacco expenditure",    "Alcoholic beverages and tobacco"),
    "02.1":   ("Alcoholic beverages expenditure",                      "Spirits, wine, beer"),
    "02.2":   ("Tobacco expenditure",                                  "Cigarettes, cigars, tobacco"),
    # 03 – Clothing and footwear
    "03":     ("Total clothing and footwear expenditure",              "Clothing and footwear"),
    "03.1":   ("Clothing expenditure",                                 "Garments, clothing materials, services"),
    "03.2":   ("Footwear expenditure",                                 "Shoes and repair services"),
    # 04 – Housing, water, electricity, gas and other fuels
    "04":     ("Total housing, water, electricity, gas expenditure",   "Housing, water, electricity, gas"),
    "04.1":   ("Actual rentals for housing",                           "Rent payments"),
    "04.2":   ("Imputed rentals for housing",                          "Imputed rent for owner-occupiers"),
    "04.3":   ("Maintenance and repair of the dwelling expenditure",   "Maintenance, repairs, materials"),
    "04.4":   ("Water supply and miscellaneous services expenditure",  "Water, refuse, sewerage"),
    "04.5":   ("Electricity, gas and other fuels expenditure",         "Electricity, gas, heating fuels"),
    # 05 – Furnishings, household equipment and routine maintenance
    "05":     ("Total furnishings and household equipment expenditure", "Furnishings and household equipment"),
    "05.1":   ("Furniture and furnishings, carpets expenditure",       "Furniture, carpets, repair"),
    "05.2":   ("Household textiles expenditure",                       "Curtains, bedding, linen"),
    "05.3":   ("Household appliances expenditure",                     "Fridges, washing machines, repair"),
    "05.4":   ("Glassware, tableware and household utensils expenditure", "Glassware, china, cutlery, kitchenware"),
    "05.5":   ("Tools and equipment for house and garden expenditure",  "Tools, equipment, repairs"),
    "05.6":   ("Goods and services for routine household maintenance",  "Cleaning products, household services"),
    # 06 – Health
    "06":     ("Total health expenditure",                             "Health"),
    "06.1":   ("Medical products, appliances and equipment expenditure","Pharmaceuticals, medical appliances"),
    "06.2":   ("Outpatient services expenditure",                      "Medical, dental, paramedical services"),
    "06.3":   ("Hospital services expenditure",                        "Hospital, nursing home services"),
    # 07 – Transport
    "07":     ("Total transport expenditure",                          "Transport"),
    "07.1":   ("Purchase of vehicles expenditure",                     "Cars, motorcycles, bicycles"),
    "07.2":   ("Operation of personal transport equipment expenditure", "Fuel, maintenance, repairs, parts"),
    "07.3":   ("Transport services expenditure",                       "Public transport, taxi, other services"),
    # 08 – Communication
    "08":     ("Total communication expenditure",                      "Communication"),
    "08.1":   ("Postal services expenditure",                          "Postage"),
    "08.2":   ("Telephone and telefax equipment expenditure",          "Phone purchase, repair"),
    "08.3":   ("Telephone and telefax services expenditure",           "Phone bills, subscriptions"),
    # 09 – Recreation and culture
    "09":     ("Total recreation and culture expenditure",             "Recreation and culture"),
    "09.1":   ("Audio-visual, photographic and information processing equipment expenditure", "TVs, computers, cameras"),
    "09.2":   ("Other major durables for recreation and culture expenditure", "Sports equipment, campers, boats"),
    "09.3":   ("Other recreational items, gardens, pets expenditure",  "Games, toys, hobby materials, pets"),
    "09.4":   ("Recreational and cultural services expenditure",       "Cinema, sports, TV subscriptions"),
    "09.5":   ("Newspapers, books and stationery expenditure",         "Books, newspapers, stationery"),
    "09.6":   ("Package holidays expenditure",                         "All-inclusive holidays"),
    # 10 – Education
    "10":     ("Total education expenditure",                          "Education"),
    "10.1":   ("Pre-primary and primary education expenditure",        "Primary school fees, books, materials"),
    "10.2":   ("Secondary education expenditure",                      "Secondary school fees, books, materials"),
    "10.3":   ("Post-secondary non-tertiary education expenditure",    "Post-secondary fees, books, materials"),
    "10.4":   ("Tertiary education expenditure",                       "University fees, books, materials"),
    "10.5":   ("Education not definable by level expenditure",         "Adult education, other courses"),
    # 11 – Restaurants and hotels
    "11":     ("Total restaurants and hotels expenditure",             "Restaurants and hotels"),
    "11.1":   ("Catering services expenditure",                        "Restaurants, cafes, canteens"),
    "11.2":   ("Accommodation services expenditure",                   "Hotels, hostels, campsites"),
    # 12 – Miscellaneous goods and services
    "12":     ("Total miscellaneous goods and services expenditure",   "Miscellaneous goods and services"),
    "12.1":   ("Personal care expenditure",                            "Hairdressing, toiletries, cosmetics"),
    "12.3":   ("Personal effects n.e.c. expenditure",                  "Jewelry, watches, luggage"),
    "12.4":   ("Social protection expenditure",                        "Homes for elderly, disabled, childcare"),
    "12.5":   ("Insurance expenditure",                                "Life, health, home insurance"),
    "12.6":   ("Financial services n.e.c. expenditure",                "Bank charges, fees"),
    "12.7":   ("Other services n.e.c. expenditure",                    "Legal services, funeral, other"),
}

_ZERO_USAGE = {"input": 0, "output": 0, "cache_creation": 0, "cache_read": 0}

# ─────────────────────────────────────────────────────────────────────────────
# COICOP DETECTION FOR INDIRECT-TAX MEASURES
# This is the single home of the expenditure-category logic; extraction.py
# imports detect_coicop() from here.
#
# Resolution order (first rule that applies wins):
#   0. Reviewed manual override for the measure text (_COICOP_MANUAL_OVERRIDES)
#   1. Specific categories named in the measure text        -> those categories
#   2. VAT named in the measure text                        -> ALL divisions
#   3. Specific categories named in the extracted summary   -> those categories
#   4. VAT named in the summary                             -> ALL divisions
#   5. Generic excise, generic indirect taxes, customs duties or packaging
#      levies in the measure text or summary                -> ALL divisions
#   6. Otherwise                                            -> UNRESOLVED
# Non-consumption indirect taxes follow reviewed conventions: financial
# stamp duties and transaction taxes -> 12.6; administrative fees, court fees,
# fines and licences -> 12.7; property transfer and registration taxes -> 04.1;
# carbon and environmental energy taxes -> 04.5 and 07.2; tolls and vehicle
# circulation taxes -> 07.2; digital services taxes -> 08.3.
# The measure text (narrative record) takes precedence over the model-written
# summary. A rate change that names a category (e.g. water moved from the
# reduced to the standard rate) is routed to that category, not to ALL.
# There is no default category: an unmatched measure is never assigned to
# division 12.
#
# Matching: keywords shorter than _STEM_MIN_LEN characters must match a whole
# word; longer keywords are stems and need only a word boundary on the left
# (so 'tabacch' matches 'tabacchi' but 'bar' does not match 'barrels', and
# 'oli' does not match inside 'gasolio'). All matching categories are
# returned; a broader code is dropped when a more specific code of the same
# branch is present (04 is dropped if 04.5 matched).
# ─────────────────────────────────────────────────────────────────────────────

COICOP_ALL        = "ALL"
COICOP_UNRESOLVED = "UNRESOLVED"
_COICOP_DIVISIONS = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"]
_STEM_MIN_LEN     = 5

# Order matters only for readability and for the fuel guard: every entry is
# tested. Services (11) and energy (04.5) precede food so that, e.g.,
# 'serviços de alimentação' is not read as food.
_COICOP_KEYWORDS = [
    (
        ['gasolio', 'benzina', 'diesel', 'carburant', 'accise sui carburant', 'accise energet',
         'gasoil', 'essence', 'accises sur les carburants', 'taxe intérieure', 'ticpe', 'gasolina',
         'gasóleo', 'gasoleo', 'combustible', 'carburante',
         'impuesto especial sobre hidrocarburos', 'ieh', 'impuestos especiales energía',
         'gasolina', 'gasóleo', 'combustível', 'isp', 'imposto sobre produtos petrolíferos',
         'kraftstoff', 'benzin', 'mineralöl', 'energiesteuer auf kraftstoffe', 'kfz-steuer',
         'kraftfahrzeugsteuer', 'brandstofaccijns', 'accijns op brandstof', 'benzine',
         'motorrijtuigenbelasting', 'mrb', 'polttoaine', 'polttoainevero', 'bensiini',
         'ajoneuvovero', 'brændstof', 'vægtafgift', 'καύσιμα', 'βενζίνη', 'πετρέλαιο κίνησης',
         'τέλη κυκλοφορίας', 'combustíveis', 'iuc', 'imposto único de circulação', 'motor tax',
         'fuel duty', 'mineral oil tax', 'carbon tax on fuel', 'motorfuel', 'biofuel', 'biocarburant', 'biobrandstof', 'biokraftstoff', 'fuels', 'petroleum product', 'energy products', 'hydrocarbon', 'hidrocarburo', 'lubrificant', 'lubricant', 'eurovignet', 'toll', 'tolls', 'pedagg', 'portagem', 'scut', 'motorway', 'highway toll', 'registration plate', 'nummerplaat', 'circulation tax', 'taxe de circulation', 'verkeersbelasting', 'vans', 'mineral oil', 'gazole', 'smeermiddel'],
        '07.2', 'Operation of personal transport equipment'),
    (
        ['hotel', 'albergo', 'alberghi', 'hostel', 'campeggio', 'accommodation', 'hôtel',
         'hébergement', 'auberge', 'camping', 'gîte', 'alojamiento', 'hostal', 'camping',
         'turismo rural', 'beherbergung', 'übernachtung', 'nächtigung', 'logies', 'majoitus',
         'hotelli', 'overnatning', 'διαμονή', 'ξενοδοχ', 'alojamento'],
        '11.2', 'Accommodation services'),
    (
        ['ristorante', 'restaurant', 'bar', 'mensa', 'canteen', 'catering', 'ristorazion',
         'fast food', 'restauration', 'cantine', 'restauration collective', 'snack',
         'restaurante', 'hostelería', 'cafetería', 'comedor', 'gastronomie',
         'restaurantdienstleistung', 'horeca', 'ravintola', 'εστίαση', 'restauração',
         'serviços de alimentação', 'catering services', 'food services', 'débits de boissons', 'debits de boissons'],
        '11.1', 'Catering services'),
    (
        ['turism', 'tourism', 'ospitalita', 'tourisme', 'hospitalité', 'turismo', 'hospitalidad'],
        '11', 'Restaurants and hotels'),
    (
        ['elettricit', 'electric', 'gas natural', 'energia termica', 'teleriscald',
         'riscaldamento', 'heating', 'luce', 'metano', 'gas domestico', 'électricité', 'gaz',
         'chauffage', 'fioul', 'énergie domestique',
         "contribution au service public de l'électricité", 'cspe', 'electricidad', 'gas natural',
         'calefacción', 'energía eléctrica', 'impuesto sobre la electricidad',
         'impuesto eléctrico', 'suministro eléctrico', 'tarifa eléctrica', 'eletricidade',
         'gás natural', 'taxa de carbono', 'erdgas', 'gas', 'strom', 'stromsteuer', 'heizöl',
         'fernwärme', 'heizstoffe', 'aardgas', 'elektriciteit', 'stroom', 'energiebelasting',
         'stadsverwarming', 'sähkö', 'sähkövero', 'kaasu', 'lämmitys', 'kaukolämpö', 'elafgift',
         'energiafgift', 'naturgas', 'fjernvarme', 'ηλεκτρικό ρεύμα', 'ηλεκτρική ενέργεια',
         'φυσικό αέριο', 'πετρέλαιο θέρμανσης', 'gás', 'electricity', 'natural gas', 'heating oil',
         'district heating', 'heatingoil', 'elettric', 'utenze elettriche', 'coal', 'kolen', 'steenkool', 'kerosene', 'peat', 'turve', 'verbruiksschijven', 'ticgn', 'other fuels', 'solid fuel'],
        '04.5', 'Electricity, gas and other fuels'),
    (
        ['energia', 'energy', 'énergie', 'energía'],
        '04.5', 'Electricity, gas and other fuels'),
    (
        ['televisore', 'schermo tv', 'monitor', 'display', 'hightech', 'high-tech'],
        '09.1', 'Audio-visual equipment'),
    (
        ['pane', 'bread', 'cereali', 'cereals', 'pasta', 'riso', 'rice', 'farina', 'pain',
         'céréales', 'farine', 'blé', 'pan', 'cereales', 'arroz', 'harina', 'trigo', 'maíz'],
        '01.1.1', 'Bread and cereals'),
    (
        ['carne', 'meat', 'bovino', 'suino', 'pollame', 'poultry', 'salumi', 'macellar', 'viande',
         'bœuf', 'porc', 'poulet', 'veau', 'agneau', 'carne de vacuno', 'carne de cerdo',
         'aves de corral', 'embutido', 'charcutería', 'cordero', 'ternera', 'pollo'],
        '01.1.2', 'Meat'),
    (
        ['pesce', 'fish', 'seafood', 'prodotti ittici', 'poisson', 'fruits de mer',
         'produits de la pêche', 'pescado', 'mariscos', 'productos del mar'],
        '01.1.3', 'Fish and seafood'),
    (
        ['latte', 'milk', 'formaggio', 'cheese', 'uova', 'eggs', 'latticin', 'dairy', 'lait',
         'fromage', 'oeufs', 'œufs', 'produits laitiers', 'leche', 'queso', 'huevos', 'lácteos',
         'yogur', 'mantequilla'],
        '01.1.4', 'Milk, cheese and eggs'),
    (
        ['olio', 'oli', 'fats', 'grassi', 'burro', 'butter', 'margarina', 'huile', 'beurre',
         'matières grasses', 'corps gras', 'aceite', 'aceites', 'grasas', 'mantequilla'],
        '01.1.5', 'Oils and fats'),
    (
        ['frutta', 'fruit', 'agrumi', 'fruits', 'agrumes', 'fruta', 'frutas', 'cítricos',
         'naranjas'],
        '01.1.6', 'Fruit'),
    (
        ['verdura', 'vegetabl', 'ortaggi', 'legumi', 'légumes', 'légumineuses', 'verduras',
         'hortalizas', 'legumbres', 'patatas', 'verdura'],
        '01.1.7', 'Vegetables'),
    (
        ['zucchero', 'sugar', 'dolciumi', 'cioccolat', 'confection', 'marmellat', 'jam', 'honey',
         'miele', 'sucre', 'confiserie', 'chocolat', 'confiture', 'miel', 'azúcar', 'azucar',
         'dulces', 'chocolate', 'mermelada', 'miel', 'bollería', 'makeiset', 'suklaa', 'sukker',
         'fedtafgift'],
        '01.1.8', 'Sugar, jam, honey, chocolate'),
    (
        ['bevande analcolich', 'soft drink', 'sugar tax', 'succhi', 'acque mineral', 'caffe',
         'coffee', 'tea', 'boissons non alcoolisées', 'jus de fruits', 'eau minérale', 'thé',
         'café', 'soda', 'limonade', 'bebidas no alcohólicas', 'bebidas sin alcohol',
         'aguas minerales', 'zumo', 'zumos', 'refrescos', 'impuesto sobre bebidas azucaradas',
         'tè', 'frisdrank', 'verbruiksbelasting', 'niet-alcoholische dranken', 'suikertaks',
         'virvoitusjuoma', 'sodavand', 'sukkerafgift', 'zuckersteuer', 'bebidas açucaradas',
         'bebidas azucaradas', 'sugary drinks', 'sugar-sweetened', 'sweetened beverage', 'sweetened drink', 'sugary', 'bevande zuccherate', 'sugar tax', 'sweeteneddrink', 'soft-drink', 'beverage tax', 'getränkesteuer', 'getraenkesteuer'],
        '01.2', 'Non-alcoholic beverages'),
    (
        ['aliment', 'food', 'generi alimentari', 'prodotti alimentari', 'iva aliment',
         'beni alimentari', 'denrées alimentaires', 'produits alimentaires', 'alimentation',
         'alimentos', 'productos alimenticios', 'iva alimentos', 'tipo reducido alimentos',
         'voedsel', 'levensmiddelen', 'btw laag tarief voedsel', 'lebensmittel', 'nahrungsmittel',
         'voedingsmiddelen', 'elintarvike', 'ruoka', 'fødevarer', 'τρόφιμα'],
        '01.1', 'Food'),
    (
        ['beni di prima necessita', 'first necessity', 'paniere', 'tva alimentaire',
         'taux réduit alimentaire', 'produits de première nécessité',
         'productos de primera necesidad', 'bienes básicos'],
        '01', 'Food and non-alcoholic beverages'),
    (
        ['tabacch', 'tobacco', 'sigarett', 'cigarett', 'sigaro', 'cigar', 'prodotti del tabacco',
         'tabac', 'cigarettes', 'cigares', 'droits sur le tabac', 'tabaco', 'cigarrillos',
         'cigarros', 'impuesto sobre el tabaco', 'labores del tabaco', 'tabaksteuer', 'tabak',
         'zigarette', 'tabaksaccijns', 'tupakka', 'tupakkavero', 'tobaksafgift', 'cigaretter',
         'καπνός', 'τσιγάρ', 'heated tobacco', 'e-cigarette', 'sigarette elettroniche', 'accijnszegel', 'excise stamp', 'tax stamp', 'meest gevraagde prijsklasse'],
        '02.2', 'Tobacco'),
    (
        ['alcol', 'alcohol', 'birra', 'beer', 'vino', 'wine', 'spirit', 'grappa', 'whisky',
         'liquore', 'alcolici', 'distillati', 'bevande alcolich', 'alcool', 'bière', 'vin',
         'spiritueux', 'droits sur les alcools', 'bebidas alcohólicas', 'bebidas alcoholicas',
         'cerveza', 'vino', 'impuesto sobre el alcohol', 'impuesto sobre bebidas', 'licores',
         'alkoholsteuer', 'biersteuer', 'bier', 'schaumwein', 'branntwein', 'alcoholaccijns',
         'wijn', 'alkoholivero', 'olut', 'viini', 'alkohol', 'øl', 'spiritus', 'ølafgift',
         'αλκοόλ', 'μπύρα', 'κρασί', 'bebidas alcoólicas', 'cerveja', 'biermix', 'beer duty', 'alcohol duty', 'spirits duty', 'wine duty', 'beverage tax', 'getränkesteuer', 'getraenkesteuer', 'sparkling wine', 'sekt', 'cider'],
        '02.1', 'Alcoholic beverages'),
    (
        ['scarpe', 'footwear', 'calzatur', 'chaussures', 'chaussure'],
        '03.2', 'Footwear'),
    (
        ['abbigliament', 'vestiario', 'clothing', 'tessil', 'tessuto', 'garment', 'vêtements',
         'habillement', 'textile', 'confection'],
        '03.1', 'Clothing'),
    (
        ['moda', 'fashion'],
        '03', 'Clothing and footwear'),
    (
        ['affitt', 'locazion', 'canone locazion', 'canone affitto', 'rent', 'rental', 'imu',
         'tasi', 'property tax', 'tassa rifiut', 'abitazion', 'immobil', 'loyer', 'location',
         'taxe foncière', "taxe d'habitation", 'logement', 'alquiler', 'arrendamiento', 'ibi',
         'vivienda', 'inmueble', 'alquileres', 'deducción por alquiler', 'deducción por vivienda',
         'renda', 'arrendamento', 'imi', 'imposto municipal sobre imóveis', 'habitação própria',
         'crédito habitação', 'imt', 'précompte immobilier', 'onroerende voorheffing', 'loyer',
         'huurprijs', 'bonus logement', 'woonbonus', 'miete', 'wohnbeihilfe', 'grundsteuer',
         'vuokra', 'asumistuki', 'ενοίκιο', 'μίσθωμα', 'ενφια', 'φόρος ακίνητης περιουσίας',
         'στέγαση', 'propertytransfer', 'residential property', 'commercial property', 'non-res propert', 'property transfer', 'imposte ipotecarie', 'ipotecari', 'catastal', 'cadastral', 'imposta di registro', 'imposte di registro', 'household charge', 'local property tax', 'registration dut', 'registration fees', 'registratierecht', "droits d'enregistrement", 'diritti di registro', 'husleje', 'boligstøtte', 'boligsikring', 'ejendomsværdiskat', 'grundskyld'],
        '04.1', 'Actual rentals for housing'),
    (
        ['manutenzione', 'riparazioni', 'repair', 'ristrutturazion', 'renovation', 'rénovation',
         'travaux', 'entretien', 'réparation logement', 'rehabilitación', 'reformas',
         'mantenimiento vivienda', 'obras', 'zonnepanelen', 'solar panel', 'photovolta',
         'fotovolta', 'solceller', 'φωτοβολταϊκ', 'painéis solares', 'paneles solares',
         'heat pump', 'warmtepomp', 'wärmepumpe', 'lämpöpumppu', 'varmepumpe', 'isolatie',
         'dämmung', 'insulation', 'concrete', 'mica', 'pyrite'],
        '04.3', 'Maintenance and repair of dwelling'),
    (
        ['acqua', 'water', 'acquedott', 'idric', 'fognatur', 'rifiuti', 'refuse', 'tari',
         'sewerage', 'tassa rifiut', 'raccolta rifiut', 'eau', 'assainissement',
         'collecte des ordures', 'déchets ménagers', 'agua', 'abastecimiento', 'saneamiento',
         'residuos urbanos', 'tasa basura', 'recogida de basuras', 'afvalstoffenheffing',
         'leidingwater', 'belasting op leidingwater', 'abwasser', 'jätevesi', 'affaldsafgift', 'afvalstoffenbelasting', 'waste tax', 'landfill tax', 'taxe sur les déchets', 'tgap déchets', 'tares', 'waste'],
        '04.4', 'Water supply and miscellaneous services'),
    (
        ['casa', 'housing', 'abitativ', 'immobil', 'logement', 'habitation', 'immobilier',
         'vivienda', 'habitación', 'inmobiliario'],
        '04', 'Housing, water, electricity, gas'),
    (
        ['mobili', 'mobilio', 'furniture', 'arredament', 'tappeti', 'carpet', 'meubles',
         'mobilier', 'tapis', 'revêtements de sol'],
        '05.1', 'Furniture and furnishings, carpets'),
    (
        ['biancheria', 'lenzuola', 'curtains', 'tende', 'household textil', 'linge de maison',
         'rideaux', 'tissus ménagers'],
        '05.2', 'Household textiles'),
    (
        ['elettrodomestici', 'appliance', 'lavatrice', 'frigorifero', 'fridge', 'lavastoviglie',
         'électroménager', 'appareils ménagers', 'réfrigérateur', 'lave-linge'],
        '05.3', 'Household appliances'),
    (
        ['stoviglie', 'glassware', 'pentol', 'tableware', 'utensil', 'posate', 'vaisselle',
         'verres', 'casseroles', 'ustensiles'],
        '05.4', 'Glassware, tableware and household utensils'),
    (
        ['attrezzi', 'tools', 'garden', 'giardino', 'outils', 'outillage', 'jardin'],
        '05.5', 'Tools and equipment for house and garden'),
    (
        ['pulizia', 'cleaning', 'detergent', 'household maintenance', 'nettoyage',
         'produits ménagers', 'détergents'],
        '05.6', 'Goods and services for routine household maintenance'),
    (
        ['ospedale', 'hospital', 'ricovero', 'degenza', 'nursing home', 'hôpital',
         'hospitalisation', 'clinique', 'séjour hospitalier', 'hospital', 'hospitalización',
         'ingreso hospitalario', 'clínica'],
        '06.3', 'Hospital services'),
    (
        ['visita medica', 'outpatient', 'ambulatorio', 'dentist', 'dentista', 'paramedic',
         'fisioterapia', 'médecin', 'soins ambulatoires', 'dentiste', 'consultation médicale',
         'paramédical', 'kinésithérapie', 'infirmier', 'médico', 'consulta médica', 'dentista',
         'fisioterapia', 'atención primaria', 'especialista', 'copago sanitario',
         'consulta médica', 'médico de família', 'taxa moderadora', 'cuidados de saúde primários',
         'médecin généraliste', 'huisarts', 'ticket modérateur', 'remgeld', 'mutuelle',
         'mutualiteit', 'hausarzt', 'facharzt', 'e-card', 'lääkäri', 'terveyskeskus',
         'kela-korvaus', 'ιατρός', 'γιατρός', 'ιατρική περίθαλψη', 'νοσοκομειακή περίθαλψη'],
        '06.2', 'Outpatient services'),
    (
        ['farmac', 'medicinali', 'medicine', 'pharmaceutical', 'ticket sanitario', 'copayment',
         'dispositivi medici', 'medical device', 'protesi', 'médicaments', 'pharmacie',
         'ticket modérateur', 'franchise médicale', 'dispositifs médicaux', 'prothèse', 'optique',
         'medicamentos', 'farmacia', 'copago farmacéutico', 'receta médica',
         'productos farmacéuticos', 'prótesis', 'óptica', 'gafas', 'medicamentos',
         'comparticipação', 'taxa moderadora', 'receita médica', 'óculos', 'arzneimittel',
         'geneesmiddelen', 'lääkkeet', 'lægemidler', 'φάρμακα', 'læge', 'praktiserende læge', 'sygesikring', 'sundhedsydelser'],
        '06.1', 'Medical products, appliances and equipment'),
    (
        ['sanit', 'health', 'salute', 'spesa sanitaria', 'santé', 'assurance maladie',
         'dépenses de santé', 'sanidad', 'salud', 'gasto sanitario', 'sistema nacional de salud',
         'SNS', 'seguro médico', 'saúde', 'serviço nacional de saúde', 'despesa com saúde'],
        '06', 'Health'),
    (
        ['benzina', 'gasolio', 'diesel', 'petrol', 'carburant', 'accise sui carburant',
         'accise energet', 'bollo auto', 'assicurazione auto', 'rc auto', 'manutenzione veicol',
         'vehicle operation', 'fuel', 'essence', 'gasoil', 'vignette', 'assurance automobile',
         'ticpe', 'entretien véhicule', 'réparation véhicule', 'gasolina', 'gasóleo', 'gasoleo',
         'impuesto especial hidrocarburos'],
        '07.2', 'Operation of personal transport equipment'),
    (
        ['acquisto auto', 'acquisto veicol', 'auto nuova', 'autovettur', 'purchase of vehicle',
         'immatricolazion', 'tassa immatricolazion', 'imposta veicol', 'achat voiture',
         'achat véhicule', 'voiture neuve', "taxe à l'immatriculation", 'compra de vehículo',
         'matriculación', 'impuesto matriculación', 'impuesto sobre vehículos', 'IVTM',
         'adquisición de vehículos', 'bpm', 'autovero', 'registreringsafgift', 'τέλος ταξινόμησης',
         'isv', 'imposto sobre veículos', 'vrt', 'vehicle registration tax',
         'normverbrauchsabgabe', 'nova', 'vehicle tax', 'vehicle-registration', 'registration tax', 'houderschapsbelasting', 'eurovignette', 'road usage', 'maut', 'vehicle weight', 'weight duty', 'company car', 'bestelauto', 'luxury vehicle', 'polluting vehicle', 'malus automobile', 'imposto automóvel', 'autobelasting', 'taxe de mise en circulation', 'tmc', 'second-hand vehicle', 'schone auto', 'clean car', 'electric vehicle', 'evs'],
        '07.1', 'Purchase of vehicles'),
    (
        ['trasporto pubblic', 'biglietti', 'treno', 'autobus', 'metro', 'ferrovi', 'aere',
         'airline', 'taxi', 'volo', 'navigazion', 'public transport', 'transport en commun',
         'train', 'bus', 'métro', 'avion', 'billet', 'sncf', 'ratp',
         'tarification sociale transport', 'transporte público', 'tren', 'autobús', 'autobus',
         'metro', 'avión', 'billete', 'abono transporte', 'renfe', 'tarjeta transporte',
         'bonificación transporte', 'transportes públicos', 'passe social', 'comboio', 'cp',
         'metro', 'autocarro', 'transport en commun', 'openbaar vervoer', 'sncb', 'nmbs', 'stib',
         'mivb', 'tec', 'de lijn', 'öffentlicher verkehr', 'öbb', 'klimaticket',
         'pendlerpauschale', 'julkinen liikenne', 'vr', 'μέσα μαζικής μεταφοράς',
         'δημόσιες συγκοινωνίες', 'εισιτήριο', 'μετρό', 'λεωφορείο', 'öpnv', 'nahverkehr',
         'deutschlandticket', 'joukkoliikenne', 'kollektiv trafik', 'air passenger tax',
         'luchtvaartbelasting', 'flugabgabe', 'luftverkehrsteuer', 'vliegbelasting', 'passenger transport', 'air transport', 'flight tax', 'ticket tax', 'vliegtaks', 'luchtvaart', 'zeevaart', 'aviation', 'air travel', 'travel tax', 'air ticket', 'ticket duty', 'offentlig transport', 'dsb', 'pendlerkort'],
        '07.3', 'Transport services'),
    (
        ['autoveicol', 'veicol', 'moto', 'vehicle', 'trasport', 'véhicule', 'transport',
         'mobilité', 'vehículo', 'vehículos', 'automóvil', 'transporte', 'movilidad'],
        '07', 'Transport'),
    (
        ['posta', 'postale', 'postal', 'francobollo', 'courrier', 'poste', 'timbre', 'correos',
         'correo postal', 'sellos'],
        '08.1', 'Postal services'),
    (
        ['acquisto telefono', 'phone purchase', 'telefax equipment', 'achat téléphone',
         'téléphone mobile neuf', 'compra de teléfono', 'móvil nuevo', 'smartphone'],
        '08.2', 'Telephone and telefax equipment'),
    (
        ['telefon', 'telecom', 'internet', 'mobile', 'bolletta telefon', 'abbonamento telefonico',
         'comunicazion', 'téléphone', 'télécommunication', 'forfait mobile', 'abonnement internet',
         'haut débit', 'fibre optique', 'teléfono', 'telecomunicaciones', 'tarifa móvil',
         'internet', 'banda ancha', 'fibra óptica', 'servicios de telecomunicaciones', 'digital services', 'digital service', 'web tax', 'digital transactions tax', 'services numériques', 'services du numérique', 'servizi digitali', 'servicios digitales', 'impuesto servicios digitales', 'digitale diensten'],
        '08.3', 'Telephone and telefax services'),
    (
        ['canone rai', 'canone tv', 'abbonamento rai', 'abbonamento televisiv',
         'licenza televisiv', 'redevance audiovisuelle', "contribution à l'audiovisuel public",
         'contribution audiovisuelle', 'rundfunkbeitrag', 'rundfunkgebühr', 'gez', 'ard', 'zdf',
         'glücksspiel', 'kansspelbelasting', 'arpajaisvero', 'spilafgift', 'τυχερά παιχνίδια',
         'apostas', 'lotería', 'loterías', 'betting duty', 'lotteri', 'lottery', 'games', 'tvlicence'],
        '09.4', 'Recreational and cultural services'),
    (
        ['tv', 'television', 'televisione', 'computer', 'fotografi', 'audio-visual', 'hi-fi',
         'videocamera', 'télévision', 'équipement audiovisuel', 'ordinateur', 'appareil photo'],
        '09.1', 'Audio-visual equipment'),
    (
        ['barca', 'boat', 'camper', 'sports equipment', 'attrezzatura sportiva', 'bateau',
         'équipement sportif'],
        '09.2', 'Major durables for recreation'),
    (
        ['giocattol', 'toys', 'hobby', 'animali domestici', 'pets', 'giardino', 'jouets',
         'animaux domestiques', 'jardinage'],
        '09.3', 'Recreational items, gardens, pets'),
    (
        ['libro', 'libri', 'books', 'giornali', 'newspaper', 'riviste', 'magazine', 'stationery',
         'cartoleria', 'livres', 'journaux', 'revues', 'papeterie', 'presse', 'bücher',
         'zeitungen', 'boeken', 'dagbladen', 'kirjat', 'sanomalehti', 'bøger', 'aviser', 'βιβλία',
         'livros'],
        '09.5', 'Newspapers, books and stationery'),
    (
        ['vacanze', 'holiday', 'pacchetto vacanze', 'package holiday', 'turismo', 'viaggio',
         'vacances', 'forfait touristique', 'tourisme', 'voyage'],
        '09.6', 'Package holidays'),
    (
        ['cinema', 'teatro', 'concert', 'sport', 'abbonamento tv', 'canone rai', 'canone tv',
         'abbonamento rai', 'streaming', 'gioco', 'gambling', 'betting', 'video game', 'videogame',
         'gaming', 'scommess', 'lotteria', 'gratta', 'slot', 'lotto', 'giochi',
         'cultural services', 'servizi ricreativi', 'cinéma', 'théâtre', 'spectacle', 'jeux',
         'paris sportifs', 'loterie', 'services culturels'],
        '09.4', 'Recreational and cultural services'),
    (
        ['svago', 'recreation', 'cultura', 'intrattenimento', 'loisirs', 'culture',
         'divertissement'],
        '09', 'Recreation and culture'),
    (
        ['universita', 'university', 'tertiar', 'laurea', 'tasse universitarie', 'université',
         'frais de scolarité', 'droits universitaires', 'enseignement supérieur', 'universidad',
         'tasas universitarias', 'matrícula universitaria', 'enseñanza superior', 'third level',
         'student contribution', 'susi grant', 'higher education',
         'universität', 'studiengebühren', 'hochschule', 'bafög', 'ensino superior', 'propinas',
         'ação social escolar', 'bolsa de estudo'],
        '10.4', 'Tertiary education'),
    (
        ['scuola media', 'scuola superior', 'secondary education', 'liceo', 'lycée', 'collège',
         'enseignement secondaire', 'enseñanza secundaria', 'ESO', 'bachillerato', 'instituto'],
        '10.2', 'Secondary education'),
    (
        ['scuola elementare', 'scuola primaria', 'asilo', 'primary education', 'pre-primary',
         'école primaire', 'enseignement primaire', 'crèche', 'école maternelle',
         'enseñanza primaria', 'educación primaria', 'guardería', 'escuela infantil'],
        '10.1', 'Pre-primary and primary education'),
    (
        ['formazione', 'adult education', 'corso', 'education', 'formation', 'éducation',
         'apprentissage', 'educación', 'formación', 'enseñanza', 'formación profesional'],
        '10', 'Education'),
    (
        ['assicurazion', 'insurance', 'polizza', 'rc', 'vita assicurativa', 'assurance',
         "prime d'assurance", 'mutuelle', 'seguro', 'seguros', 'póliza', 'prima de seguro',
         'versicherungsteuer', 'assurantiebelasting', 'vakuutusmaksuvero', 'forsikringsafgift',
         'impuesto sobre primas de seguros', 'insurance premium tax'],
        '12.5', 'Insurance'),
    (
        ['banca', 'bank', 'servizi bancari', 'commissioni', 'financial services', 'finanziari',
         'banque', 'services bancaires', 'frais bancaires', 'services financiers',
         'servicios bancarios', 'comisiones bancarias', 'financial transaction', 'transactions financières', 'ttf', 'stock exchange', 'börsenumsatzsteuer', 'boersenumsatzsteuer', 'credit contract', 'kreditvertrag', 'deposit account', 'financial instrument', 'financial securit', 'bills of exchange', 'cheque', 'credit card', 'charge card', 'atm', 'laser card', 'financial card', 'money transfer', 'capital duty', 'consumer credit', 'bond interest', 'financial sector', 'thincap', 'groen beleggen', 'preferential loan', 'share transfer', 'transazioni finanziarie', 'prodotti finanziari'],
        '12.6', 'Financial services n.e.c.'),
    (
        ['cura personal', 'personal care', 'parrucchier', 'cosmetici', 'toiletries',
         'igiene personal', 'soins personnels', 'coiffeur', 'cosmétiques', 'hygiène',
         'cuidado personal', 'peluquería', 'cosméticos', 'higiene personal', 'hygiene product', 'intimate hygiene', 'sanitary product', 'assorbenti', 'tampon'],
        '12.1', 'Personal care'),
    (
        ['protezione sociale', 'social protection', 'anziani', 'disabili', 'childcare',
         'asilo nido', 'elderly', 'disabled', 'protection sociale', 'personnes âgées',
         'personnes handicapées', "garde d'enfants", 'dépendance', 'protección social',
         'dependencia', 'discapacidad', 'personas mayores', 'ingreso mínimo vital',
         'abono de família', 'rendimento social de inserção', 'rsi', 'subsídio de desemprego',
         'complemento solidário para idosos', 'csi', 'prestações sociais',
         'allocations familiales', 'kinderbijslag', "revenu d'intégration", 'leefloon', 'grapa',
         'igo', 'titres-services', 'dienstencheques', 'chômage', 'werkloosheid',
         'familienbeihilfe', 'familienbonus', 'kinderbetreuungsgeld', 'arbeitslosengeld',
         'notstandshilfe', 'pflegegeld', 'lapsilisä', 'toimeentulotuki', 'työttömyysturva',
         'asumistuki', 'kansaneläke', 'επίδομα ανεργίας', 'επίδομα τέκνων',
         'οικογενειακά επιδόματα', 'ελάχιστο εγγυημένο εισόδημα', 'κοινωνικό εισόδημα αλληλεγγύης',
         'σύνταξη', 'εισφορά αλληλεγγύης', 'kontanthjælp', 'dagpenge', 'sygedagpenge', 'folkepension', 'førtidspension', 'børnetilskud', 'børneydelse', 'boligydelse'],
        '12.4', 'Social protection'),
    (
        ['gioielli', 'jewelry', 'orologio', 'watch', 'luggage', 'bagagli', 'personal effects',
         'bijoux', 'montre', 'bagages', 'effets personnels', 'joyas', 'equipaje',
         'efectos personales'],
        '12.3', 'Personal effects n.e.c.'),
    (
        ['servizi legali', 'legal', 'funerale', 'funeral', 'servizi vari', 'other services',
         'services juridiques', 'funérailles', 'services divers', 'servicios jurídicos',
         'servicios varios', 'lawyer', 'avocat', 'advocaten', 'notari', 'notaries', 'bailiff', 'huissier', 'stamp dut', 'imposta di bollo', 'imposto do selo', 'imposto de selo', 'court fee', 'tasas jurisdiccionales', 'tasas judiciales', 'penal fine', 'fines', 'passport', 'secretarial', 'diritti di segreteria', 'administrative fee', 'diritti di copia', 'cancelleri', 'naturalisation', 'naturalization', 'patente', 'business-licence', 'business licence', 'licence fee', 'license', 'expeditierecht', 'forwarding duty', 'shipping duty', 'mining tax'],
        '12.7', 'Other services n.e.c.'),
]

_GENERAL_VAT_KEYWORDS = [
    'moms', 'merværdiafgift', 'momssats', 'punktafgift', 'punktafgifter',
    'algemeen tarief', 'aliquota base', 'aliquota iva', 'aliquota iva ordinaria',
    'aliquota ordinaria', 'aliquote iva', 'alv', 'arvonlisävero', 'btw', 'btw-tarief',
    'ermäßigte steuersatz', 'ermäßigter satz', 'ermäßigter steuersatz', 'hoog tarief',
    'imposta sul valore aggiunto', 'impuesto sobre el valor añadido', 'iva', 'laag tarief',
    'mehrwertsteuer', 'moms', 'momssats', 'mwst', 'normalsteuersatz', 'omzetbelasting',
    'reduced rate', 'reduced vat rate', 'regelsatz', 'regelsteuersatz', 'standard rate',
    'standard vat rate', 'taux de tva', 'taux intermédiaire', 'taux normal tva', 'taux réduit',
    'taux réduit tva', 'taxa intermédia', 'taxa normal', 'taxa normal de iva',
    'taxa reduzida de iva', 'taxe sur la valeur ajoutée', 'tipo general', 'tipo general iva',
    'tipo reducido', 'tipo reducido iva', 'tipos impositivos', 'tva', 'umsatzsteuer', 'ust', 'vat',
    'verlaagd tarief', 'κανονικός συντελεστής', 'μειωμένοι συντελεστές φπα',
    'μειωμένος συντελεστής', 'φπα', 'φόρος προστιθέμενης αξίας',
]

# Carbon pricing and generic environmental energy taxes fall on heating
# energy and on motor fuel. They map to both 04.5 and 07.2 unless the text
# names a specific energy product, in which case the specific match stands.
_ENERGY_BASKET_KEYWORDS = [
    'carbon tax', 'carbon pric', 'carbon component', 'carbon levy', 'composante carbone', 'taxe carbone',
    'co2-bepreisung', 'co2-preis', 'co2 tax', 'co2-tax', 'co2-heffing', 'co2-afgift', 'co2-avgift',
    'hiilidioksidivero', 'φόρος άνθρακα', 'environmental dut', 'environment-based tax', 'environmental tax',
    'milieubelasting', 'miljøafgift', 'miljoeafgift', 'air pollution dut',
]

_GENERAL_INDIRECT_KEYWORDS = [
    'value-added tax', 'value added tax', 'indirect tax', 'indirect-tax', 'taxes on good', 'taxes indirectes',
    'consumption tax', 'imposte sui consumi', 'reverse charge', 'inversione contabile', 'customs dut',
    'douanerechten', 'invoerrechten', 'droits de douane', 'gatt', 'packaging', 'verpakking', 'plastic tax',
    'pvc', 'phthalat', 'e-commerce', 'digital platform', 'ecotax', 'écotaxe',
]

_GENERIC_EXCISE_KEYWORDS = [
    'accise', 'accises', 'excise', 'excise duties', 'excise duty', 'accijnzen', 'accijns',
    'verbrauchsteuer', 'verbrauchsteuern', 'valmistevero', 'punktafgift', 'punktafgifter',
    'ειδικός φόρος κατανάλωσης', 'εφκ', 'impuestos especiales', 'imposto especial de consumo',
    'iec',
]


def _kw_regex(kw: str) -> "re.Pattern":
    kw   = kw.lower()
    body = re.escape(kw)
    if len(kw) < _STEM_MIN_LEN:
        return re.compile(r"(?<!\w)" + body + r"(?!\w)")
    return re.compile(r"(?<!\w)" + body)


_COMPILED_CATEGORIES = [([_kw_regex(k) for k in kws], code, label)
                        for kws, code, label in _COICOP_KEYWORDS]
_VAT_RX     = [_kw_regex(k) for k in _GENERAL_VAT_KEYWORDS]
_EXCISE_RX  = [_kw_regex(k) for k in _GENERIC_EXCISE_KEYWORDS]
_GENERAL_RX = [_kw_regex(k) for k in _GENERAL_INDIRECT_KEYWORDS]
_BASKET_RX  = [_kw_regex(k) for k in _ENERGY_BASKET_KEYWORDS]


def _any(patterns, text: str) -> bool:
    return any(p.search(text) for p in patterns)


# Compound phrases rewritten to a single token before matching, so that the
# word 'fuel' inside 'heating fuel' is not read as motor fuel (07.2).
_PHRASE_NORMALISATION = [
    (r"heating[- ]?(fuel|oil)s?|fuel[- ]oil|heavy[- ]oil|heizöl|fioul|gasolio (da |per )?riscaldamento|gasóleo de calefacción|stookolie|lämmitysöljy|fyringsolie|πετρέλαιο θέρμανσης", "heatingoil"),
    (r"sugar[- ]sweetened|sweetened (beverages?|drinks?)|sugary (beverages?|drinks?)|sugar tax|zuckersteuer|suikertaks|sukkerafgift", "sweeteneddrink"),
    (r"(motor|transport|road|automotive)[- ]fuels?", "motorfuel"),
    (r"(rai )?(public )?(television|tv|broadcast) licen[cs]e( fee)?|redevance audiovisuelle|canone (rai|tv)", "tvlicence"),
]


# When a specific code matches, generic codes reached through the same words
# are dropped: a stamp duty on financial instruments is 12.6, not also 12.7;
# a stamp duty on property transfers is 04.1.
_SUPPRESSES = {
    "12.6": {"12.7"},
    "12.5": {"12.7"},
    "04.1": {"12.7"},
    "09.4": {"12.7", "04.1"},
}

# Reviewed decisions for measures whose text names no category and no general
# scope. Keyed by lower-cased, whitespace-normalised measure text.
_COICOP_MANUAL_OVERRIDES = {
    "overig (aanhangige maatregelen)": [("ALL", "All consumption (unspecified pending indirect-tax measures)")],
    "mineral oil duty": [("07.2", "Operation of personal transport equipment"),
                         ("04.5", "Electricity, gas and other fuels")],
}


def _normalise(text: str) -> str:
    for pattern, token in _PHRASE_NORMALISATION:
        text = re.sub(pattern, token, text)
    return text


def _match_categories(text: str) -> list[tuple[str, str]]:
    text = _normalise(text)
    hits: list[tuple[str, str]] = []
    for patterns, code, label in _COMPILED_CATEGORIES:
        if code not in [h[0] for h in hits] and _any(patterns, text):
            hits.append((code, label))
    codes = [h[0] for h in hits]
    hits = [(c, l) for c, l in hits
            if not any(o != c and o.startswith(c + ".") for o in codes)]
    codes = [h[0] for h in hits]
    suppressed = set().union(*[_SUPPRESSES.get(c, set()) for c in codes]) if codes else set()
    hits = [(c, l) for c, l in hits if c not in suppressed]
    if not hits and _any(_BASKET_RX, text):
        hits = [("04.5", "Electricity, gas and other fuels"),
                ("07.2", "Operation of personal transport equipment")]
    return sorted(hits)


def detect_coicop(measure: str, summary: str = "") -> list[tuple[str, str]]:
    """
    Returns a list of (COICOP_code, label) for an indirect-tax measure.
    Special codes: [("ALL", ...)] for measures that apply to consumption in
    general; [("UNRESOLVED", ...)] when nothing can be identified.

    Resolution order:
      0. reviewed manual override for the measure text
      1. specific categories named in the measure text (carbon and generic
         environmental taxes -> 04.5 and 07.2 when no product is named)
      2. VAT named in the measure text                        -> ALL
      3. specific categories named in the extracted summary
      4. VAT named in the summary                             -> ALL
      5. generic excise, generic indirect taxes, customs duties or packaging
         levies named in the measure text or summary          -> ALL
      6. otherwise                                            -> UNRESOLVED
    """
    m = str(measure or "").lower()
    s = str(summary or "").lower()
    key = re.sub(r"\s+", " ", m).strip()
    if key in _COICOP_MANUAL_OVERRIDES:
        return sorted(_COICOP_MANUAL_OVERRIDES[key])

    def _general(text):
        if _any(_VAT_RX, text):
            return [(COICOP_ALL, "All consumption subject to VAT")]
        if _any(_EXCISE_RX, text):
            return [(COICOP_ALL, "All consumption (generic excise measure, products not named)")]
        if _any(_GENERAL_RX, text):
            return [(COICOP_ALL, "All consumption (general indirect-tax measure)")]
        return None

    all_vat = [(COICOP_ALL, "All consumption subject to VAT")]
    for text in (m, s):
        cats = _match_categories(text)
        if cats:
            return cats
        if _any(_VAT_RX, text):
            return all_vat
    for text in (m, s):
        general = _general(text)
        if general:
            return general
    return [(COICOP_UNRESOLVED, "Expenditure category not identified")]


def encode_expenditure_category(cats: list[tuple[str, str]]) -> str:
    """Serialises detect_coicop() output as 'code|label;code|label'."""
    return ";".join(f"{c}|{l}" for c, l in cats)


def decode_expenditure_category(value: str) -> list[tuple[str, str]]:
    out = []
    for part in str(value or "").split(";"):
        part = part.strip()
        if not part or part in ("NA", "null"):
            continue
        code, _, label = part.partition("|")
        out.append((code.strip(), label.strip() or code.strip()))
    return out


def _map_expenditure_hbs(target_details: dict):
    """
    Deterministic HBS mapping for expenditure-based (indirect tax) measures.
    Reads target_expenditure_category set by _fix_expenditure_target()
    (format 'code|label;code|label', or 'ALL|...', or 'UNRESOLVED|...').
    Returns (result_dict, usage_dict) or None if the field is absent.
    No API call. UNRESOLVED measures return an explicit non-mapping instead of
    a default category, so that they surface for manual review.
    """
    cats = decode_expenditure_category(target_details.get("target_expenditure_category", ""))
    if not cats:
        return None

    if cats[0][0] == COICOP_UNRESOLVED:
        result = {
            "eurostat_mapping_found":     False,
            "primary_survey":             "HBS",
            "eurostat_variables":         [],
            "secondary_surveys":          [],
            "filter_conditions_combined": f"{COICOP_UNRESOLVED}: {cats[0][1]} -- manual review required",
        }
        print(f"      -> HBS deterministic: UNRESOLVED ({cats[0][1]})")
        return result, dict(_ZERO_USAGE)

    if cats[0][0] == COICOP_ALL:
        codes = [(d, _HBS_COICOP_MAP[d][1]) for d in _COICOP_DIVISIONS]
        scope = "general VAT rate change: taxable consumption in every COICOP division"
    else:
        codes, scope = [], "indirect tax on specific consumption categories"
        for code, label in cats:
            if code not in _HBS_COICOP_MAP:
                parent = code.rsplit(".", 1)[0]
                if parent not in _HBS_COICOP_MAP:
                    print(f"      -> HBS deterministic: unknown COICOP code {code}, skipped")
                    continue
                code = parent
            codes.append((code, label))
        if not codes:
            return _map_expenditure_hbs({"target_expenditure_category":
                                         f"{COICOP_UNRESOLVED}|unknown COICOP code"})

    variables = []
    for code, label in codes:
        var_label, section = _HBS_COICOP_MAP[code]
        variables.append({
            "survey":         "HBS",
            "variable_code":  code,
            "variable_label": var_label,
            "variable_value": ">0",
            "value_label":    f"Household has positive expenditure on {label}",
            "confidence":     "high",
            "rationale":      f"{scope}; COICOP {code} ({section}).",
        })

    result = {
        "eurostat_mapping_found":     True,
        "primary_survey":             "HBS",
        "eurostat_variables":         variables,
        "secondary_surveys":          ["EU-SILC"],
        "filter_conditions_combined": " OR ".join(f"HBS.{c} > 0" for c, _ in codes),
    }
    print(f"      -> HBS deterministic: COICOP {', '.join(c for c, _ in codes)}")
    return result, dict(_ZERO_USAGE)


def map_to_eurostat(
    target_summary: str,
    target_details: dict,
    cached_dict_prefix: list,
    client: anthropic.Anthropic,
    country: str = "ITA",
) -> tuple[dict, dict]:
    """
    Calls the mapping model (config.MODEL_MAPPING) to map a target population to Eurostat survey variables.

    Returns:
        (mapping_result, usage_dict)
    """
    # Fast path: expenditure-based measures -> deterministic HBS, no model call
    hbs_result = _map_expenditure_hbs(target_details)
    if hbs_result is not None:
        return hbs_result

    def _fmt(key: str) -> str:
        v = target_details.get(key)
        return str(v) if v not in (None, "", "null", "NA") else "NA"

    user_content = MAPPING_PROMPT_TEMPLATE.format(
        target_summary=target_summary,
        target_age_min=_fmt("target_age_min"),
        target_age_max=_fmt("target_age_max"),
        target_income_min=_fmt("target_income_min"),
        target_income_max=_fmt("target_income_max"),
        target_income_type=_fmt("target_income_type"),
        target_employment_status=_fmt("target_employment_status"),
        target_household_type=_fmt("target_household_type"),
        target_sector=_fmt("target_sector"),
        target_geographic=_fmt("target_geographic"),
        target_other_criteria=_fmt("target_other_criteria"),
    )

    messages = [{
        "role": "user",
        "content": cached_dict_prefix + [{"type": "text", "text": user_content}],
    }]

    response = _call_api(client, messages)

    usage = {
        "input":          response.usage.input_tokens,
        "output":         response.usage.output_tokens,
        "cache_creation": getattr(response.usage, "cache_creation_input_tokens", 0),
        "cache_read":     getattr(response.usage, "cache_read_input_tokens",     0),
    }

    raw = re.sub(
        r"^```json\s*|\s*```$", "",
        response.content[0].text.strip(),
        flags=re.MULTILINE,
    )

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"    WARNING: JSON parse error (mapping) — {e}")
        result = {
            "eurostat_mapping_found": False,
            "primary_survey": "NA",
            "eurostat_variables": [],
            "secondary_surveys": [],
            "filter_conditions_combined": "NA",
        }

    # Regional override: add DB040 if geographic targeting detected
    result = _apply_regional_mapping(result, target_details, country)

    return result, usage


# ─────────────────────────────────────────────────────────────────────────────
# REGIONAL MAPPING  (mechanical — no Claude needed)
# ─────────────────────────────────────────────────────────────────────────────

def _apply_regional_mapping(
    result: dict, target_details: dict, country: str
) -> dict:
    """
    If geographic targeting is present and matches a known NUTS-2 region,
    adds DB040 to the mapping. Runs after the mapping call.
    """
    target_geo = str(target_details.get("target_geographic", "")).lower()
    if not target_geo or target_geo in ("na", "null", "none", ""):
        return result

    region_map = REGIONAL_MAPPINGS.get(country.upper(), {})
    for region_name, nuts_code in region_map.items():
        if region_name in target_geo:
            already_mapped = any(
                v.get("variable_code") == "DB040"
                for v in result.get("eurostat_variables", [])
            )
            if not already_mapped:
                result.setdefault("eurostat_variables", []).append({
                    "survey":         "EU_SILC",
                    "variable_code":  "DB040",
                    "variable_label": "Region (NUTS 2)",
                    "variable_value": nuts_code,
                    "value_label":    region_name.title(),
                    "confidence":     "high",
                    "rationale":      f"Geographic targeting: {region_name}",
                })
                result["eurostat_mapping_found"] = True
                result.setdefault("primary_survey", "EU_SILC")
                print(f"      → Regional mapping: {region_name.title()} → DB040={nuts_code}")
            break

    return result


# ─────────────────────────────────────────────────────────────────────────────
# FORCE OBVIOUS MAPPINGS  (mechanical overrides / supplements)
# ─────────────────────────────────────────────────────────────────────────────
#
# The mapping model is sometimes too conservative and skips mandatory variables even when
# the criterion is unambiguous. Each block below fires independently, checks
# whether the variable is already present, and adds it if not.
#
# To add a new mandatory variable: copy an existing block and adapt.
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# SELF-DEFINED ACTIVITY STATUS: VARIABLE AND CODES BY SURVEY WAVE
# The variable and its modalities change twice within the sample period
# (EU-SILC methodological guidelines, 2024 operation):
#   PL030  2004-2008   personal file, 16+, 9 categories
#   PL031  2009-2020   personal file, 16+, 11 categories: employees and
#                      self-employed are split by full-time / part-time
#   PL032  2021-       personal file, 16+, 8 harmonised categories
# The personal-register counterpart (all ages, no full-time/part-time split) is
# RB210 to 2020 and RB211 from 2021. A condition must therefore be written on
# the variable in force in the wave the measure is evaluated against; the same
# code means different things across waves (retired is 7 in PL031, 3 in PL032).
_EMPLOYMENT_VARIABLE_BY_WAVE = [
    (2004, 2008, "PL030", "Self-defined current economic status"),
    (2009, 2020, "PL031", "Self-defined current economic status"),
    (2021, 9999, "PL032", "Self-defined current economic status"),
]

# keyword -> (PL030, PL031, PL032) codes
_EMPLOYMENT_CODES_BY_WAVE = {
    "employee":    ("1|2",  "1|2",   "1"),
    "employed":    ("1|2",  "1|2",   "1"),
    "worker":      ("1|2",  "1|2",   "1"),
    "full-time":   ("1",    "1",     "1"),
    "part-time":   ("2",    "2",     "1"),
    "self-employ": ("3|4",  "3|4",   "1"),
    "unemployed":  ("5",    "5",     "2"),
    "retired":     ("7",    "7",     "3"),
    "pension":     ("7",    "7",     "3"),
    "disab":       ("8",    "8",     "4"),
    "student":     ("6",    "6",     "5"),
    "education":   ("6",    "6",     "5"),
    "domestic":    ("9",    "10",    "6"),
    "inactive":    ("10",   "11",    "8"),
}

# Default wave when the year is not passed to force_obvious_mappings(): the
# 2009-2020 regime, which covers most of the panel.
_DEFAULT_WAVE_INDEX = 1


def employment_variable(year: int | str | None) -> tuple[str, str, int]:
    """
    Returns (variable_code, variable_label, wave_index) for the self-defined
    activity status variable in force in the given survey wave.
    """
    try:
        y = int(year)
    except (TypeError, ValueError):
        lo, hi, code, label = _EMPLOYMENT_VARIABLE_BY_WAVE[_DEFAULT_WAVE_INDEX]
        return code, label, _DEFAULT_WAVE_INDEX
    for i, (lo, hi, code, label) in enumerate(_EMPLOYMENT_VARIABLE_BY_WAVE):
        if lo <= y <= hi:
            return code, label, i
    lo, hi, code, label = _EMPLOYMENT_VARIABLE_BY_WAVE[_DEFAULT_WAVE_INDEX]
    return code, label, _DEFAULT_WAVE_INDEX


def employment_code(status_text: str, year: int | str | None) -> tuple[str, str, str]:
    """
    Returns (variable_code, value, label) for an extracted employment-status
    criterion, on the variable in force in the wave of `year`.
    """
    var, label, wave = employment_variable(year)
    text = str(status_text or "").lower()
    for key, codes in _EMPLOYMENT_CODES_BY_WAVE.items():
        if key in text:
            return var, codes[wave], key
    return var, _EMPLOYMENT_CODES_BY_WAVE["employed"][wave], "employed"


def _already_has(result: dict, *variable_codes: str) -> bool:
    return any(
        v.get("variable_code") in variable_codes
        for v in result.get("eurostat_variables", [])
    )


def force_obvious_mappings(target_details: dict, result: dict,
                           year: int | str | None = None) -> dict:
    """
    Deterministically adds mandatory Eurostat variables that the mapping model may have
    missed. Modifies `result` in place and returns it.

    Mandatory variable rules:
      ─ Age criterion      → RB081
      ─ Employment status  → PL030 / PL031 / PL032, by survey wave
      ─ Income threshold   → HY020

    `year` is the survey wave the measure is evaluated against. When it is not
    supplied the 2009-2020 variable (PL031) is used, which is what the earlier
    runs of the pipeline did.
    """
    forced: list[dict] = []

    # ── Age → RB081 ──────────────────────────────────────────────────────────
    age_min = target_details.get("target_age_min")
    age_max = target_details.get("target_age_max")
    has_age = (
        pd.notna(age_min) and str(age_min) not in ("NA", "null", "None", "")
        or
        pd.notna(age_max) and str(age_max) not in ("NA", "null", "None", "")
    )
    if has_age and not _already_has(result, "RB081", "AGE"):
        try:
            value = f"<={int(float(age_max))}" if pd.notna(age_max) else f">={int(float(age_min))}"
        except (TypeError, ValueError):
            value = "see notes"
        forced.append({
            "survey":         "EU_SILC",
            "variable_code":  "RB081",
            "variable_label": "Age",
            "variable_value": value,
            "value_label":    f"Age {value}",
            "confidence":     "high",
            "rationale":      "Forced: age criterion present in target population",
        })

    # ── Employment → RB211 ───────────────────────────────────────────────────
    emp = str(target_details.get("target_employment_status", "")).lower()
    if emp and emp not in ("na", "null", "none", "all", ""):
        if not _already_has(result, "PL030", "PL031", "PL032", "RB210", "RB211",
                            "ILOSTAT", "MAINSTAT", "EMPSTAT"):
            var, code, label = employment_code(emp, year)
            forced.append({
                "survey":         "EU_SILC",
                "variable_code":  var,
                "variable_label": "Self-defined current economic status",
                "variable_value": code,
                "value_label":    label,
                "confidence":     "high",
                "rationale":      (f"Forced: employment status '{emp[:40]}'; "
                                   f"{var} is the variable in force in wave {year or 'n.a.'}"),
            })

    # ── Income → HY020 ───────────────────────────────────────────────────────
    inc_max = target_details.get("target_income_max")
    has_income = (
        inc_max not in (None, "NA", "", "null")
        and str(inc_max) not in ("NA", "null", "None", "")
    )
    if has_income and not _already_has(result, "HY020", "HY010"):
        try:
            threshold = int(float(inc_max))
            forced.append({
                "survey":         "EU_SILC",
                "variable_code":  "HY020",
                "variable_label": "Total disposable household income",
                "variable_value": f"<={threshold}",
                "value_label":    f"Income ≤ {threshold:,}",
                "confidence":     "high",
                "rationale":      "Forced: income threshold present in target population",
            })
        except (TypeError, ValueError):
            pass

    # ── Apply forced variables ────────────────────────────────────────────────
    if forced:
        if not result.get("eurostat_mapping_found"):
            # The model returned nothing useful — use forced vars as the full mapping
            result["eurostat_mapping_found"] = True
            result["eurostat_variables"]     = forced
            result["primary_survey"]         = "EU_SILC"
            result["filter_conditions_combined"] = " AND ".join(
                f"{v['variable_code']} {v['variable_value']}" for v in forced[:3]
            )
            print(f"      → Forced mapping: {len(forced)} variable(s) added (model returned nothing)")
        else:
            result["eurostat_variables"].extend(forced)
            print(f"      → Enhanced mapping: {len(forced)} additional variable(s) added")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# FLAT EUROSTAT VALUE COLUMNS  (for Excel output)
# ─────────────────────────────────────────────────────────────────────────────

def build_eurostat_value_columns(eurostat_variables: list[dict]) -> dict[str, str]:
    """
    Converts the eurostat_variables list into flat column-name → value pairs
    for direct insertion into the output DataFrame.

    Column name format: {SURVEY}_{VARIABLE_CODE}
    e.g. EUSILC_HY020, LFS_PL111
    """
    cols: dict[str, str] = {}
    for var in eurostat_variables[:12]:
        survey = var.get("survey", "UNKNOWN").replace("_", "")
        code   = var.get("variable_code", "VAR")
        value  = var.get("variable_value", "NA")
        cols[f"{survey}_{code}"] = value
    return cols


# ─────────────────────────────────────────────────────────────────────────────
# EMPTY MAPPING RESULT  (used when target_population_found is False)
# ─────────────────────────────────────────────────────────────────────────────

EMPTY_MAPPING: dict = {
    "eurostat_mapping_found":     False,
    "primary_survey":             "NA",
    "eurostat_variables":         [],
    "secondary_surveys":          [],
    "filter_conditions_combined": "NA",
}