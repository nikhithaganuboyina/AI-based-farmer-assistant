from utils.translator import translate_text

DISEASE_REMEDIES = {
    "Apple___Apple_scab": "Apply fungicides like Captan, Mancozeb, or copper spray. Prune affected shoots and rake/burn fallen diseased leaves to stop overwintering spores.",
    "Apple___Black_rot": "Prune out dead wood, mummified fruits, and cankers. Apply Captan or sulfur-based fungicides during bud break and petal fall.",
    "Apple___Cedar_apple_rust": "Apply Myclobutanil or sulfur fungicide early in the spring. Remove nearby wild juniper/cedar bushes within 500 meters if possible.",
    "Apple___healthy": "Apple tree foliage is healthy! Maintain regular orchard sanitation, balanced NPK fertilization, and proper winter pruning.",
    "Blueberry___healthy": "Blueberry plant is healthy! Maintain acidic soil pH (4.5–5.5), ensure regular organic pine mulch, and use drip irrigation.",
    "Cherry_(including_sour)___Powdery_mildew": "Apply wettable sulfur or potassium bicarbonate sprays early. Prune overcrowded branches to improve sunlight and air circulation.",
    "Cherry_(including_sour)___healthy": "Cherry tree foliage is healthy! Ensure adequate soil moisture during fruit development and monitor for aphids or cherry fruit flies.",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Apply Azoxystrobin, Pyraclostrobin, or Propiconazole fungicides at first sign. Practice crop rotation and plow under crop debris.",
    "Corn_(maize)___Common_rust_": "Apply Mancozeb or Strobilurin fungicides if rust pustules appear before tasseling. Use rust-resistant hybrid seeds for next season.",
    "Corn_(maize)___Northern_Leaf_Blight": "Apply Chlorothalonil or Mancozeb fungicide. Avoid planting corn after corn in the same field; practice two-year crop rotation.",
    "Corn_(maize)___healthy": "Corn crop foliage is healthy! Apply balanced nitrogen top-dressing during knee-high stage and ensure regular irrigation during silking.",
    "Grape___Black_rot": "Spray Mancozeb, Myclobutanil, or Captan before bloom and 2 weeks after. Prune dense foliage and remove mummified grape clusters.",
    "Grape___Esca_(Black_Measles)": "Prune infected vines back to healthy trunk wood. Disinfect pruning shears with 10% bleach solution between cuts. Protect pruning wounds with sealant.",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Spray copper oxychloride (0.25%) or Bordeaux mixture (1%) after harvest and during wet periods. Ensure proper canopy aeration.",
    "Grape___healthy": "Grapevine is healthy! Maintain regular canopy management, shoot thinning, and timely irrigation before veraison.",
    "Orange___Haunglongbing_(Citrus_greening)": "Control Asian citrus psyllid insect vectors using systemic insecticides (e.g., Imidacloprid or Thiamethoxam). Remove and destroy severely infected trees to protect the grove.",
    "Peach___Bacterial_spot": "Apply copper-based bactericides at bud swell and petal fall. Avoid excessive nitrogen fertilizer which causes succulent, susceptible tissue.",
    "Peach___healthy": "Peach tree foliage is healthy! Keep mulch around the tree base, maintain regular watering, and apply dormant copper spray before spring bud break.",
    "Pepper,_bell___Bacterial_spot": "Spray copper hydroxide combined with Mancozeb weekly during rainy periods. Stake plants to keep leaves off damp soil and avoid overhead sprinkler watering.",
    "Pepper,_bell___healthy": "Bell pepper plant is healthy! Ensure adequate calcium to prevent blossom-end rot and maintain steady soil moisture.",
    "Potato___Early_blight": "Apply Mancozeb, Chlorothalonil, or copper fungicides every 7–10 days. Remove lower yellowing leaves and practice 3-year crop rotation.",
    "Potato___Late_blight": "Emergency action: Apply systemic fungicide (Metalaxyl + Mancozeb, Ridomil Gold, or Cymoxanil) immediately. Destroy severely blighted plants to prevent tuber infection.",
    "Potato___healthy": "Potato foliage is healthy! Hill up soil around stems to prevent tuber greening and maintain drip irrigation to keep foliage dry.",
    "Raspberry___healthy": "Raspberry canes are healthy! Prune out old fruited floricanes right after harvest and keep weed-free ground mulch.",
    "Soybean___healthy": "Soybean crop is healthy! Inoculate seeds with Rhizobium for optimal nodulation, monitor for leaf-eating caterpillars, and maintain weed control.",
    "Squash___Powdery_mildew": "Spray neem oil, wettable sulfur, or potassium bicarbonate on both upper and lower leaf surfaces. Ensure wide plant spacing for ventilation.",
    "Strawberry___Leaf_scorch": "Remove and dispose of spotted older leaves after harvest. Apply copper-based fungicide or Captan during damp spring periods.",
    "Strawberry___healthy": "Strawberry plants are healthy! Keep clean straw mulch under runners to prevent fruit soil contact and water early in the morning.",
    "Tomato___Bacterial_spot": "Spray copper hydroxide mixed with Mancozeb. Avoid handling plants when wet, disinfect garden tools, and remove lower diseased leaves.",
    "Tomato___Early_blight": "Remove bottom 12 inches of infected foliage. Spray Chlorothalonil, Mancozeb, or copper fungicide weekly. Mulch soil surface to prevent soil splash.",
    "Tomato___Late_blight": "Urgent: Spray Metalaxyl + Mancozeb (Ridomil Gold) or copper fungicide immediately. Remove and bag severely diseased plants; do not compost blighted leaves.",
    "Tomato___Leaf_Mold": "Improve greenhouse airflow and lower humidity below 85%. Prune dense suckers and apply copper or Chlorothalonil spray.",
    "Tomato___Septoria_leaf_spot": "Clip off infected lower leaves immediately. Apply Chlorothalonil or Mancozeb spray and lay down clean straw or plastic mulch around bases.",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spray neem oil, insecticidal soap, or Abamectin miticide directly onto undersides of leaves. Wash foliage with strong water spray in dry dusty weather.",
    "Tomato___Target_Spot": "Apply Chlorothalonil or Azoxystrobin fungicide. Improve plant row spacing and weed out wild nightshade weeds.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Control whitefly vectors using yellow sticky traps and sprays of neem oil or systemic insecticides (Acetamiprid). Remove infected plants to protect healthy ones.",
    "Tomato___Tomato_mosaic_virus": "No chemical cure. Remove and burn infected plants immediately. Wash hands and tools with soap or milk solution before handling other plants. Do not smoke near plants.",
    "Tomato___healthy": "Tomato plant is healthy! Continue regular sucker pruning, stake support, and consistent soil watering to prevent blossom end rot."
}

# Structured symptoms & possible causes for all 38 PlantVillage classes
DISEASE_METADATA = {
    "Apple___Apple_scab": {
        "symptoms": "Olive-green to dark brown velvety spots on leaves and fruit, causing curling, yellowing, and premature leaf drop.",
        "causes": "Fungal infection (Venturia inaequalis) favored by cool, wet spring weather and overwintering fallen leaves.",
    },
    "Apple___Black_rot": {
        "symptoms": "Small purple specks on leaves expanding into 'frogeye' brown spots with purple borders; firm dark rot on fruit.",
        "causes": "Fungus (Botryosphaeria obtusa) surviving in dead wood, bark cankers, and mummified fruit during warm humid weather.",
    },
    "Apple___Cedar_apple_rust": {
        "symptoms": "Bright yellow-orange spots on upper leaf surfaces that develop tiny black dots and orange spore tubes underneath.",
        "causes": "Fungus (Gymnosporangium juniperi-virginianae) requiring both apple and nearby cedar/juniper hosts in spring rain.",
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "symptoms": "White powdery fungal coating on young leaves and shoot tips, causing puckering, curling, and stunted growth.",
        "causes": "Fungus (Podosphaera clandestina) thriving in warm, humid days, shaded canopies, and poor air circulation.",
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "symptoms": "Long, narrow rectangular gray-to-tan lesions running parallel to leaf veins, eventually merging to blight large leaf areas.",
        "causes": "Fungus (Cercospora zeae-maydis) spreading from previous corn residue under high humidity and warm temperatures.",
    },
    "Corn_(maize)___Common_rust_": {
        "symptoms": "Small oval reddish-brown powdery pustules scattered on both upper and lower leaf surfaces.",
        "causes": "Airborne fungal spores (Puccinia sorghi) favored by cool-to-moderate temperatures (16–25°C) and prolonged leaf wetness.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "symptoms": "Large cigar-shaped grayish-green to tan lesions (2.5–15 cm long) starting on lower leaves and moving upward.",
        "causes": "Fungus (Exserohilum turcicum) surviving on crop debris and spreading during wet, moderately warm weather.",
    },
    "Grape___Black_rot": {
        "symptoms": "Tan circular leaf spots with dark reddish-brown margins and tiny black dots; berries shrivel into hard black mummies.",
        "causes": "Fungus (Guignardia bidwellii) overwintering in mummified clusters and splashing upward during spring rains.",
    },
    "Grape___Esca_(Black_Measles)": {
        "symptoms": "'Tiger-stripe' yellowing and reddish-brown scorching between leaf veins; dark speckles on ripening berries.",
        "causes": "Complex of wood-infecting fungi entering vines through pruning wounds and spreading through vascular tissue.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "symptoms": "Irregular dark brown to reddish spots with yellow halos on older leaves, leading to scorching and early defoliation.",
        "causes": "Fungal infection (Pseudocercospora vitis) favored by wet foliage, dense shaded canopies, and humid weather.",
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "symptoms": "Asymmetrical blotchy yellowing/mottling across leaf veins, stunted shoots, and small bitter lopsided green fruit.",
        "causes": "Bacterial pathogen (Candidatus Liberibacter asiaticus) transmitted by Asian citrus psyllid insects.",
    },
    "Peach___Bacterial_spot": {
        "symptoms": "Small dark angular water-soaked spots on leaves that turn purple-brown and drop out, leaving a 'shot-hole' appearance.",
        "causes": "Bacterium (Xanthomonas arboricola pv. pruni) spread by wind-driven rain, high humidity, and tender nitrogen-rich growth.",
    },
    "Pepper,_bell___Bacterial_spot": {
        "symptoms": "Small water-soaked spots turning dark brown with greasy appearance and yellow halos; heavily spotted leaves drop early.",
        "causes": "Xanthomonas bacteria introduced via infected seeds or splashed from soil by overhead watering and heavy rain.",
    },
    "Potato___Early_blight": {
        "symptoms": "Dark brown circular lesions with concentric 'target-board' rings starting on older lower leaves, surrounded by yellow halos.",
        "causes": "Fungus (Alternaria solani) overwintering in soil/debris and favored by warm temperatures, heavy dew, and plant stress.",
    },
    "Potato___Late_blight": {
        "symptoms": "Water-soaked dark green to black irregular blotches on leaf tips/margins with white fuzzy mold underneath in damp weather.",
        "causes": "Oomycete (Phytophthora infestans) spreading rapidly in cool, wet, cloudy conditions via windborne spores and infected tubers.",
    },
    "Squash___Powdery_mildew": {
        "symptoms": "White talcum-like powdery patches on upper and lower leaf surfaces, gradually yellowing and drying out the foliage.",
        "causes": "Powdery mildew fungi (Podosphaera xanthii) favored by dense foliage, shade, and humid stagnant air.",
    },
    "Strawberry___Leaf_scorch": {
        "symptoms": "Numerous small dark purple-to-brown blotches with irregular edges (no white center) that merge, turning leaf edges scorched and brown.",
        "causes": "Fungus (Diplocarpon earliana) spreading by splashing rain and thriving in cool, damp, crowded strawberry beds.",
    },
    "Tomato___Bacterial_spot": {
        "symptoms": "Tiny dark brown-black circular spots with slight yellow halos on leaves, stems, and raised scabby spots on fruit.",
        "causes": "Xanthomonas bacteria spread through contaminated seed, rain splash, overhead irrigation, and handling wet plants.",
    },
    "Tomato___Early_blight": {
        "symptoms": "Dark brown concentric-ring spots ('bull's-eye' pattern) on older lower leaves followed by yellowing and defoliation.",
        "causes": "Fungus (Alternaria solani) splashing from infested soil onto lower foliage during warm, humid periods.",
    },
    "Tomato___Late_blight": {
        "symptoms": "Large pale-green to dark brown water-soaked blotches on leaves and stems with white downy growth on undersides in wet weather.",
        "causes": "Oomycete (Phytophthora infestans) spreading explosively in cool, wet, foggy conditions from infected plants or tubers.",
    },
    "Tomato___Leaf_Mold": {
        "symptoms": "Pale green-to-yellow patches on upper leaf surfaces with velvety olive-green to brown mold on the corresponding undersides.",
        "causes": "Fungus (Passalora fulva) thriving in high humidity (>85%), poor ventilation, and crowded greenhouse canopies.",
    },
    "Tomato___Septoria_leaf_spot": {
        "symptoms": "Many small circular spots with dark brown borders and light gray/tan centers dotted with tiny black fungal specks.",
        "causes": "Fungus (Septoria lycopersici) overwintering on crop debris and splashing onto lower leaves during warm rainy weather.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "symptoms": "Fine yellow/white stippling speckles on upper leaves, bronzing, and delicate silk webbing on leaf undersides.",
        "causes": "Two-spotted spider mite infestation (Tetranychus urticae) exploding rapidly in hot, dry, dusty conditions.",
    },
    "Tomato___Target_Spot": {
        "symptoms": "Small pinpoint brown spots enlarging into circular brown lesions with concentric rings and yellow borders.",
        "causes": "Fungus (Corynespora cassiicola) favored by warm temperatures, frequent leaf wetness, and poor canopy airflow.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "symptoms": "Severe upward curling and cupping of leaves, bright yellow margins, stunted bushy plants, and flower drop.",
        "causes": "Viral disease transmitted by silverleaf whiteflies (Bemisia tabaci) feeding on young tomato foliage.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "symptoms": "Light- and dark-green mottled mosaic patterns on leaves, leaf distortion, curling, and stunted fruit growth.",
        "causes": "Highly stable Tobacco/Tomato mosaic virus spread mechanically by contaminated hands, tools, seeds, and tobacco contact.",
    },
}


def get_disease_solution(disease_name, lang="en"):
    """
    Returns an actionable agronomic treatment / solution for the detected plant disease,
    translated into the farmer's preferred language.
    """
    solution_en = DISEASE_REMEDIES.get(
        disease_name,
        "Consult your local agricultural extension officer (Krishi Vigyan Kendra) or apply recommended broad-spectrum protective organic or copper-based bio-fungicide.",
    )
    if lang == "en":
        return solution_en
    try:
        return translate_text(solution_en, lang)
    except Exception:
        return solution_en


def get_disease_details(disease_name, lang="en"):
    """
    Returns structured disease details:
      health_status: 'Healthy' | 'Diseased'
      symptoms: str
      causes: str
      treatment: str
    All text fields are translated into lang when lang != 'en'.
    """
    is_healthy = "healthy" in str(disease_name).lower()
    if is_healthy:
        symptoms_en = "No visible disease spots, lesions, blight, or abnormal discoloration detected on the foliage."
        causes_en = "None — the plant shows normal, vigorous leaf growth."
    else:
        meta = DISEASE_METADATA.get(disease_name, {})
        symptoms_en = meta.get(
            "symptoms",
            "Abnormal spots, discoloration, or surface lesions observed on the leaf blade.",
        )
        causes_en = meta.get(
            "causes",
            "Typically linked to fungal, bacterial, viral, or pest stress under favorable temperature and moisture conditions.",
        )

    treatment_en = DISEASE_REMEDIES.get(
        disease_name,
        "Consult your local agricultural extension officer (Krishi Vigyan Kendra) or apply recommended broad-spectrum protective organic or copper-based bio-fungicide.",
    )

    def _tr(val):
        if lang == "en" or not val:
            return val
        try:
            return translate_text(val, lang)
        except Exception:
            return val

    return {
        "health_status": "Healthy" if is_healthy else "Diseased",
        "symptoms": _tr(symptoms_en),
        "causes": _tr(causes_en),
        "treatment": _tr(treatment_en),
    }
