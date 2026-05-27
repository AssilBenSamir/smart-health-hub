import os
import re
import json
import time
import torch
import logging
from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from langdetect import detect, LangDetectException

from flask_cors import CORS


BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(BASE_DIR, '..', 'models', 'xlm_roberta_final')
LABEL_MAPPING = os.path.join(BASE_DIR, '..', 'data', 'label_mapping.json')

CONFIDENCE_THRESHOLD = 0.70
MAX_LENGTH           = 128
DEVICE               = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info(f'Loading model from {MODEL_PATH}')
logger.info(f'Device: {DEVICE}')

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

with open(LABEL_MAPPING, 'r', encoding='utf-8') as f:
    label_mapping = json.load(f)

id2label = {int(k): v for k, v in label_mapping.items()}
logger.info(f'Model loaded — {len(id2label)} specialties')

SPECIALTY_BASE_SCORE = {
    'Cardiologie'       : 70,
    'Neurologie'        : 65,
    'Pneumologie'       : 65,
    'Gastroentérologie' : 45,
    'Orthopédie'        : 40,
    'Ophtalmologie'     : 40,
    'Psychiatrie'       : 40,
    'Urologie'          : 40,
    'Gynécologie'       : 40,
    'Dermatologie'      : 25,
    'ORL'               : 25,
    'Endocrinologie'    : 25,
}

URGENCY_KEYWORDS = {
    'critical': {
        'words': [
            'cannot breathe', 'chest pain', 'heart attack', 'stroke',
            'unconscious', 'bleeding heavily', 'severe pain', 'paralysis',
            'ne peut pas respirer', 'douleur thoracique', 'infarctus',
            'perdu connaissance', 'saignement abondant', 'douleur intense',
            'paralysie', 'crise cardiaque',
            'لا يتنفس', 'ألم شديد', 'نزيف حاد', 'فقدان الوعي', 'شلل'
        ],
        'score': 95
    },
    'high': {
        'words': [
            'sudden', 'acute', 'severe', 'worst', 'unbearable',
            'cannot walk', 'high fever', 'vomiting blood', 'fainting',
            'soudain', 'aigu', 'sévère', 'insupportable', 'forte fièvre',
            'vomit du sang', 'ne peut pas marcher', 'évanouissement',
            'مفاجئ', 'حاد', 'شديد', 'حمى عالية', 'إغماء'
        ],
        'score': 75
    },
    'moderate': {
        'words': [
            'getting worse', 'few days', 'persistent', 'recurring',
            'empire', 'quelques jours', 'persistant', 'récurrent',
            'يتفاقم', 'أيام قليلة', 'مستمر', 'متكرر'
        ],
        'score': 50
    },
    'routine': {
        'words': [
            'mild', 'slight', 'weeks', 'months', 'chronic', 'manageable',
            'léger', 'semaines', 'mois', 'chronique', 'supportable',
            'خفيف', 'أسابيع', 'أشهر', 'مزمن'
        ],
        'score': 25
    }
}

# Patterns temporels pour extraire la durée depuis le texte libre
DURATION_PATTERNS = [
    # Anglais
    (r'since (this morning|today|an hour|hours ago)', 'hours',    1),
    (r'(\d+)\s*hour',                                 'hours',    None),
    (r'since yesterday',                              'days',     1),
    (r'(\d+)\s*day',                                  'days',     None),
    (r'(\d+)\s*week',                                 'weeks',    None),
    (r'(\d+)\s*month',                                'months',   None),
    (r'(\d+)\s*year',                                 'years',    None),
    # Français
    (r'depuis (ce matin|aujourd\'hui|une heure)',      'hours',    1),
    (r'depuis (\d+)\s*heure',                         'hours',    None),
    (r'depuis hier',                                  'days',     1),
    (r'depuis (\d+)\s*jour',                          'days',     None),
    (r'depuis (\d+)\s*semaine',                       'weeks',    None),
    (r'depuis (\d+)\s*mois',                          'months',   None),
    (r'depuis (\d+)\s*an',                            'years',    None),
    # Arabe
    (r'منذ (الصباح|اليوم|ساعة)',                      'hours',    1),
    (r'منذ (\d+)\s*ساعة',                             'hours',    None),
    (r'منذ الأمس',                                    'days',     1),
    (r'منذ (\d+)\s*يوم',                              'days',     None),
    (r'منذ (\d+)\s*أسبوع',                            'weeks',    None),
    (r'منذ (\d+)\s*شهر',                              'months',   None),
    (r'منذ (\d+)\s*سنة',                              'years',    None),
]

DURATION_TO_DAYS = {
    'hours' : 0.1,
    'days'  : 1,
    'weeks' : 7,
    'months': 30,
    'years' : 365,
}

LANG_MAP = {
    'fr': 'French',
    'ar': 'Arabic',
    'en': 'English',
}

app = Flask(__name__)


def detect_language(text: str) -> str:
    try:
        code = detect(text)
        return LANG_MAP.get(code, 'English')
    except LangDetectException:
        return 'Unknown'


def extract_duration(symptoms: str) -> dict:
    """
    Extrait la durée des symptômes depuis le texte libre.
    Retourne duration_days et duration_label.
    Symptômes très récents (heures) = plus urgent.
    Symptômes anciens (mois/années) = plus chronique = moins urgent en urgence aiguë.
    """
    text = symptoms.lower()

    for pattern, unit, fixed_value in DURATION_PATTERNS:
        match = re.search(pattern, text)
        if match:
            if fixed_value is not None:
                quantity = fixed_value
            else:
                try:
                    quantity = int(match.group(1))
                except (IndexError, ValueError):
                    quantity = 1

            duration_days = quantity * DURATION_TO_DAYS[unit]

            if duration_days <= 0.5:
                label = 'last few hours'
            elif duration_days <= 2:
                label = 'last 1-2 days'
            elif duration_days <= 7:
                label = 'last week'
            elif duration_days <= 30:
                label = 'last month'
            else:
                label = 'chronic (over a month)'

            return {
                'duration_days' : round(duration_days, 1),
                'duration_label': label,
                'detected'      : True
            }

    return {
        'duration_days' : None,
        'duration_label': 'not specified',
        'detected'      : False
    }


def duration_urgency_bonus(duration_days) -> int:
    """
    Symptômes très récents et aigus = bonus d'urgence.
    Symptômes très anciens = pas de bonus (chronique).
    """
    if duration_days is None:
        return 0
    if duration_days <= 0.5:
        return 20
    if duration_days <= 2:
        return 10
    if duration_days <= 7:
        return 5
    return 0


def calculate_urgency_score(symptoms: str, specialty: str, duration_days) -> dict:
    text          = symptoms.lower()
    base_score    = SPECIALTY_BASE_SCORE.get(specialty, 30)
    keyword_score = 0

    for level, data in URGENCY_KEYWORDS.items():
        for word in data['words']:
            if word in text:
                keyword_score = max(keyword_score, data['score'])
                break

    if keyword_score > 0:
        final_score = int((base_score * 0.4) + (keyword_score * 0.6))
    else:
        final_score = base_score

    final_score = min(100, final_score + duration_urgency_bonus(duration_days))

    if final_score >= 80:
        urgency = 'HIGH'
    elif final_score >= 45:
        urgency = 'MODERATE'
    else:
        urgency = 'ROUTINE'

    return {'urgency': urgency, 'urgency_score': final_score}


def predict_specialty(symptoms: str) -> dict:
    start  = time.time()
    inputs = tokenizer(
        symptoms,
        return_tensors='pt',
        max_length=MAX_LENGTH,
        truncation=True,
        padding='max_length'
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    probs        = torch.softmax(logits, dim=1)[0].cpu().numpy()
    top3_indices = probs.argsort()[-3:][::-1]
    top3         = [
        {'specialty': id2label[int(i)], 'confidence': float(round(probs[i], 4))}
        for i in top3_indices
    ]

    best_idx     = int(probs.argmax())
    specialty    = id2label[best_idx]
    confidence   = float(round(probs[best_idx], 4))
    inference_ms = round((time.time() - start) * 1000, 2)

    duration_info = extract_duration(symptoms)
    urgency_data  = calculate_urgency_score(
        symptoms, specialty, duration_info['duration_days']
    )

    logger.info(
        f'{specialty} ({confidence:.2%}) '
        f'score={urgency_data["urgency_score"]} '
        f'duration={duration_info["duration_label"]} '
        f'in {inference_ms}ms'
    )

    return {
        'specialty'        : specialty,
        'confidence'       : confidence,
        'top3'             : top3,
        'urgency'          : urgency_data['urgency'],
        'urgency_score'    : urgency_data['urgency_score'],
        'duration'         : duration_info,
        'needs_more_info'  : confidence < CONFIDENCE_THRESHOLD,
        'inference_ms'     : inference_ms
    }

CORS(app, origins=["http://localhost:4200"])

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'JSON body required'}), 400
    if 'symptoms' not in data:
        return jsonify({'error': 'symptoms field required'}), 400

    symptoms = str(data['symptoms']).strip()
    if len(symptoms) < 3:
        return jsonify({'error': 'Symptoms too short'}), 400

    detected_lang         = detect_language(symptoms)
    result                = predict_specialty(symptoms)
    result['detected_language'] = detected_lang
    result['message']     = (
        'Pouvez-vous décrire vos symptômes avec plus de détails ?'
        if result['needs_more_info'] else None
    )

    return jsonify(result), 200


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status'     : 'ok',
        'model'      : 'xlm-roberta-base',
        'specialties': len(id2label),
        'device'     : str(DEVICE)
    }), 200


@app.route('/specialties', methods=['GET'])
def specialties():
    return jsonify({
        'specialties': list(id2label.values()),
        'count'      : len(id2label)
    }), 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)