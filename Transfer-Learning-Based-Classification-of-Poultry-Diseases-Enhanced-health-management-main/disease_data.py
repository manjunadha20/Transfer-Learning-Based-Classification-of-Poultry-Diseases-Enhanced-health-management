"""Structured veterinary reference data for the 4 PoultryDetect classes.

Class order strictly matches model training order:
['Coccidiosis', 'Healthy', 'Newcastle', 'Salmonella']
"""

CLASS_LABELS = ['Coccidiosis', 'Healthy', 'Newcastle', 'Salmonella']

DISEASE_CATALOG = {
    'Coccidiosis': {
        'key': 'coccidiosis',
        'name': 'Coccidiosis',
        'short_title': 'Parasitic Intestinal Infection',
        'severity': 'Moderate–High',
        'severity_level': 'warning',
        'contagious': 'High (via droppings & wet litter)',
        'summary': (
            'A common protozoan parasitic disease caused by Eimeria species that damages '
            'the intestinal lining of poultry, reducing nutrient absorption and growth.'
        ),
        'treatment': (
            'Treat with anticoccidial drugs (e.g., amprolium). '
            'Maintain dry litter and proper sanitation.'
        ),
        'symptoms': [
            'Bloody, mucoid, or watery droppings',
            'Ruffled feathers, droopiness, and huddled posture',
            'Reduced feed/water intake and slower weight gain',
            'Pale comb, wattles, or shanks in severe cases',
        ],
        'immediate_actions': [
            'Separate visibly weak or lethargic birds from the main flock.',
            'Consult a veterinarian before dosing anticoccidials (e.g., amprolium) in drinking water.',
            'Remove and replace damp, soiled litter immediately to break the oocyst cycle.',
            'Provide clean electrolyte-supplemented water to help prevent dehydration.',
        ],
        'prevention': [
            'Keep poultry house bedding dry, well-ventilated, and regularly turned.',
            'Prevent waterer leaks and avoid overcrowding in brooding areas.',
            'Clean and disinfect feeders, drinkers, and floors between flocks.',
            'Follow a vet-guided coccidiostat or vaccination program.',
        ],
    },
    'Healthy': {
        'key': 'healthy',
        'name': 'Healthy',
        'short_title': 'No Visible Disease Detected',
        'severity': 'Normal',
        'severity_level': 'success',
        'contagious': 'Not applicable',
        'summary': (
            'Visual patterns are consistent with healthy poultry samples. No signs of '
            'Coccidiosis, Newcastle Disease, or Salmonella were flagged by the model.'
        ),
        'treatment': 'No disease detected. Keep monitoring regularly.',
        'symptoms': [
            'Alert, active posture with smooth plumage',
            'Normal, well-formed droppings with white urate cap',
            'Consistent appetite, water intake, and steady egg production',
            'Clear eyes and bright comb color',
        ],
        'immediate_actions': [
            'Continue routine daily visual flock observation.',
            'Maintain regular feeding, clean water, and litter hygiene schedules.',
            'Log this check in your flock history to establish a healthy baseline.',
        ],
        'prevention': [
            'Keep up scheduled vaccinations and biosecurity entry controls.',
            'Quarantine new or returning birds before introducing them to the flock.',
            'Ensure balanced nutrition, proper airflow, and rodent control.',
            'Sanitize equipment routinely and monitor sudden changes in droppings.',
        ],
    },
    'Newcastle': {
        'key': 'newcastle',
        'name': 'Newcastle',
        'short_title': 'Acute Viral Respiratory & Neurological Disease',
        'severity': 'Critical',
        'severity_level': 'danger',
        'contagious': 'Very High (airborne, direct contact & fomites)',
        'summary': (
            'A highly contagious viral infection (Avian Paramyxovirus-1) affecting the '
            'respiratory, digestive, and nervous systems. Rapid containment is critical.'
        ),
        'treatment': (
            'Vaccinate healthy birds. Isolate infected birds. '
            'Disinfect the environment thoroughly.'
        ),
        'symptoms': [
            'Greenish watery diarrhea',
            'Gasping, coughing, sneezing, or nasal discharge',
            'Twisted neck (torticollis), wing droop, or uncoordinated movement',
            'Sudden drop in egg production or soft-shelled eggs',
        ],
        'immediate_actions': [
            'Immediately isolate suspected birds and restrict movement between sheds.',
            'Contact a licensed veterinarian or local poultry health authority urgently.',
            'Disinfect boots, tools, crates, and housing with approved virucidal agents.',
            'Avoid moving birds, manure, or equipment off-farm until cleared by a vet.',
        ],
        'prevention': [
            'Maintain strict Newcastle vaccination schedules appropriate for flock age.',
            'Enforce farm biosecurity: footbaths, dedicated clothing, and visitor logs.',
            'Control wild bird entry and secure feed storage areas.',
            'Safely dispose of carcasses and contaminated bedding per local guidelines.',
        ],
    },
    'Salmonella': {
        'key': 'salmonella',
        'name': 'Salmonella',
        'short_title': 'Bacterial Intestinal & Systemic Infection',
        'severity': 'High',
        'severity_level': 'orange',
        'contagious': 'High (fecal-oral, feed, water & egg transmission)',
        'summary': (
            'A bacterial infection caused by Salmonella species that can cause high chick '
            'mortality, reduced flock productivity, and carries food-safety (zoonotic) risks.'
        ),
        'treatment': (
            'Use antibiotics like enrofloxacin (under vet supervision). '
            'Ensure clean feed and water supply.'
        ),
        'symptoms': [
            'White, chalky, or yellowish diarrhea (often pasting around vent)',
            'Weakness, ruffled feathers, and decreased appetite',
            'Huddling close to heat sources in young chicks',
            'Reduced hatchability and egg production drops in layers',
        ],
        'immediate_actions': [
            'Isolate affected birds and wash hands/equipment thoroughly (zoonotic risk).',
            'Have a veterinarian confirm diagnosis and prescribe targeted antibiotics if needed.',
            'Replace potentially contaminated feed and chlorinate/sanitize drinking lines.',
            'Dispose of soiled bedding securely and disinfect brooding equipment.',
        ],
        'prevention': [
            'Source chicks and hatching eggs only from Salmonella-tested hatcheries.',
            'Store feed in sealed, dry, rodent-proof containers.',
            'Sanitize drinking water regularly and clean drinkers daily.',
            'Practice strict hand hygiene when handling birds, litter, or eggs.',
        ],
    },
}

TREATMENT_ADVICE = {k: v['treatment'] for k, v in DISEASE_CATALOG.items()}

DISEASE_LIST = [DISEASE_CATALOG[label] for label in CLASS_LABELS]
