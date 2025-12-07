import os
import json
from PIL import Image

import numpy as np
import tensorflow as tf
import streamlit as st

# 🔹 Initialize session state for storing last prediction
if "prediction" not in st.session_state:
    st.session_state["prediction"] = None

if "pred_confidence" not in st.session_state:
    st.session_state["pred_confidence"] = None


# ---- Disease information: cause + suggested management ----
DISEASE_INFO = {

"Apple___Apple_scab": {
    "display_name": {
        "en": "Apple – Apple Scab",
        "hi": "सेब – एप्पल स्कैब रोग"
    },
    "symptoms": {
        "en": [
            "Olive-green to brown velvety spots on leaves",
            "Leaves may curl, yellow, and drop early",
            "Scabby, cracked spots on fruits"
        ],
        "hi": [
            "पत्तियों पर जैतूनी हरे से भूरे मखमली धब्बे",
            "पत्तियाँ मुड़ सकती हैं, पीली होकर गिर सकती हैं",
            "फलों पर खुरदरे और फटे हुए धब्बे"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Venturia inaequalis, favored by cool and wet weather.",
        "hi": "यह रोग वेंटूरिया इनइक्वालिस नामक फफूंद से होता है और ठंडे व नम मौसम में ज्यादा फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove and destroy infected leaves and fallen fruits",
            "Prune tree to improve air circulation",
            "Use recommended fungicides during early season (as per local guidelines)"
        ],
        "hi": [
            "संक्रमित पत्तियाँ और गिरे हुए फल हटा दें",
            "हवा के संचार के लिए पेड़ों की छंटाई करें",
            "स्थानीय सलाह के अनुसार फफूंदनाशक दवा का छिड़काव करें"
        ]
    }
},

"Apple___Black_rot": {
    "display_name": {
        "en": "Apple – Black Rot",
        "hi": "सेब – ब्लैक रॉट रोग"
    },
    "symptoms": {
        "en": [
            "Brown leaf spots with dark borders and concentric rings",
            "Black, shriveled (mummified) fruits",
            "Cankers on branches and trunk"
        ],
        "hi": [
            "गहरे किनारों और छल्लों वाले भूरे धब्बे",
            "काले और सूखे हुए फल",
            "टहनियों और तने पर घाव"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Botryosphaeria obtusa.",
        "hi": "यह रोग बोट्रियोस्फेरिया ओबटूसा नामक फफूंद से फैलता है।"
    },
    "treatment": {
        "en": [
            "Prune and destroy infected twigs and mummified fruits",
            "Avoid tree injuries and stress",
            "Apply recommended fungicides if disease pressure is high"
        ],
        "hi": [
            "संक्रमित टहनियाँ और सूखे फल हटाएँ",
            "पेड़ को चोट और तनाव से बचाएँ",
            "जरूरत पड़ने पर फफूंदनाशक दवा का प्रयोग करें"
        ]
    }
},

"Apple___Cedar_apple_rust": {
    "display_name": {
        "en": "Apple – Cedar Apple Rust",
        "hi": "सेब – सीडर एप्पल रस्ट रोग"
    },
    "symptoms": {
        "en": [
            "Yellow-orange leaf spots on upper side",
            "Tube-like growth on leaf underside in severe infection",
            "Can cause early leaf drop"
        ],
        "hi": [
            "पत्तों के ऊपर पीले-नारंगी धब्बे",
            "पत्तों के नीचे नली जैसा विकास",
            "समय से पहले पत्तियाँ गिर सकती हैं"
        ]
    },
    "causes": {
        "en": "Fungal disease requiring both apple and cedar for survival.",
        "hi": "यह रोग दो मेजबान पौधों (सेब और देवदार) पर फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove nearby infected cedar plants",
            "Use resistant varieties",
            "Apply preventive fungicides"
        ],
        "hi": [
            "आसपास के संक्रमित देवदार के पौधे हटाएँ",
            "प्रतिरोधी किस्मों का उपयोग करें",
            "रोकथाम के लिए दवा का छिड़काव करें"
        ]
    }
},

"Apple___healthy": {
    "display_name": {
        "en": "Apple – Healthy",
        "hi": "सेब – स्वस्थ"
    },
    "symptoms": {
        "en": ["Leaves are uniformly green", "Fruits are clean and spot-free"],
        "hi": ["पत्तियाँ हरी और एकसार हैं", "फल साफ़ और बिना धब्बों के हैं"]
    },
    "causes": {
        "en": "No disease detected.",
        "hi": "कोई रोग नहीं पाया गया।"
    },
    "treatment": {
        "en": ["Maintain irrigation and nutrition", "Regular monitoring"],
        "hi": ["सही सिंचाई व पोषण बनाए रखें", "नियमित निगरानी करें"]
    }
},

"Blueberry___healthy": {
    "display_name": {
        "en": "Blueberry – Healthy",
        "hi": "ब्लूबेरी – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are deep green and fresh",
            "No visible spots or discoloration on leaves",
            "Fruits develop normally with good size and color"
        ],
        "hi": [
            "पत्तियाँ गहरे हरे रंग की और ताज़ा होती हैं",
            "पत्तियों पर कोई धब्बे या रंग बिगड़ना नहीं होता",
            "फल सामान्य रूप से अच्छे आकार और रंग के साथ विकसित होते हैं"
        ]
    },
    "causes": {
        "en": "No disease or pest infestation is observed.",
        "hi": "कोई रोग या कीट प्रकोप नहीं देखा गया है।"
    },
    "treatment": {
        "en": [
            "Maintain proper irrigation and soil moisture",
            "Provide balanced nutrients as per crop requirement",
            "Regularly monitor plants for any early symptoms of disease or pests"
        ],
        "hi": [
            "सही सिंचाई और मिट्टी की नमी बनाए रखें",
            "फसल की ज़रूरत के अनुसार संतुलित पोषण दें",
            "रोग या कीट के शुरुआती लक्षणों के लिए पौधों की नियमित निगरानी करें"
        ]
    }
},

"Cherry___Powdery_mildew": {
    "display_name": {
        "en": "Cherry – Powdery Mildew",
        "hi": "चेरी – पाउडरी मिल्ड्यू रोग"
    },
    "symptoms": {
        "en": [
            "White, powdery fungal growth on young leaves and shoots",
            "Leaves may curl, twist, or become distorted",
            "Severe infection reduces fruit size and overall yield"
        ],
        "hi": [
            "कोमल पत्तियों और टहनियों पर सफेद पाउडर जैसा फफूंद दिखाई देता है",
            "पत्तियाँ मुड़ सकती हैं, सिकुड़ सकती हैं या आकार बिगड़ सकता है",
            "गंभीर प्रकोप में फलों का आकार और कुल उत्पादन कम हो जाता है"
        ]
    },
    "causes": {
        "en": "Fungal disease favored by warm days and cool, humid nights.",
        "hi": "यह एक फफूंद जनित रोग है जो गर्म दिन और ठंडी-नम रातों में अधिक फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove and destroy heavily infected leaves and shoots",
            "Prune plants to improve air circulation and reduce humidity",
            "Apply recommended sulfur or other fungicides as per local guidelines"
        ],
        "hi": [
            "ज़्यादा संक्रमित पत्तियाँ और टहनियाँ तोड़कर नष्ट कर दें",
            "छँटाई करके पौधों के बीच हवा का संचार और कम नमी सुनिश्चित करें",
            "स्थानीय कृषि सलाह के अनुसार गंधक या अन्य फफूंदनाशक दवाओं का छिड़काव करें"
        ]
    }
},

"Cherry___healthy": {
    "display_name": {
        "en": "Cherry – Healthy",
        "hi": "चेरी – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are clean, green, and well-formed",
            "No white powder, spots, or holes on leaves",
            "Fruits set and develop normally on branches"
        ],
        "hi": [
            "पत्तियाँ साफ, हरी और अच्छी तरह विकसित होती हैं",
            "पत्तियों पर सफेद पाउडर, धब्बे या छेद नहीं दिखाई देते",
            "फलों का बनना और विकास टहनियों पर सामान्य रूप से होता है"
        ]
    },
    "causes": {
        "en": "Plants are growing under good management without any disease.",
        "hi": "अच्छे प्रबंधन के कारण पौधों में कोई रोग नहीं है।"
    },
    "treatment": {
        "en": [
            "Continue proper pruning and orchard sanitation",
            "Provide adequate water and nutrients during flowering and fruiting",
            "Regularly inspect for early signs of powdery mildew or other diseases"
        ],
        "hi": [
            "समय-समय पर छँटाई और बाग की स्वच्छता बनाए रखें",
            "फूल और फल बनने की अवस्था में पर्याप्त पानी और पोषण दें",
            "पाउडरी मिल्ड्यू या अन्य रोगों के शुरुआती लक्षणों के लिए नियमित निरीक्षण करें"
        ]
    }
},

"Corn___Cercospora_leaf_spot": {
    "display_name": {
        "en": "Corn – Cercospora Leaf Spot (Gray Leaf Spot)",
        "hi": "मक्का – सर्कोस्पोरा लीफ स्पॉट (ग्रे लीफ स्पॉट)"
    },
    "symptoms": {
        "en": [
            "Small, rectangular gray to tan lesions between leaf veins",
            "Lesions may join together and dry large portions of the leaf",
            "Severe infection reduces photosynthesis and grain yield"
        ],
        "hi": [
            "पत्तियों की नसों के बीच छोटे, आयताकार भूरे या स्लेटी धब्बे",
            "धब्बे आपस में मिलकर पत्ती का बड़ा हिस्सा सुखा सकते हैं",
            "गंभीर प्रकोप से प्रकाश संश्लेषण और दाने की उपज कम हो जाती है"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Cercospora species, spreading in warm and humid conditions.",
        "hi": "यह सर्कोस्पोरा नामक फफूंद से होने वाला रोग है जो गर्म और नम मौसम में तेजी से फैलता है।"
    },
    "treatment": {
        "en": [
            "Avoid continuous corn cropping and follow crop rotation",
            "Use resistant or tolerant hybrids if available",
            "Apply recommended fungicides at early stage of disease as per local advice"
        ],
        "hi": [
            "लगातार मक्का की खेती न करें और फसल चक्र अपनाएँ",
            "जहाँ संभव हो, रोग-रोधी या सहनशील किस्मों का उपयोग करें",
            "रोग की शुरुआती अवस्था में स्थानीय सलाह के अनुसार फफूंदनाशक दवा का छिड़काव करें"
        ]
    }
},

"Corn___Common_rust": {
    "display_name": {
        "en": "Corn – Common Rust",
        "hi": "मक्का – कॉमन रस्ट रोग"
    },
    "symptoms": {
        "en": [
            "Reddish-brown, powdery pustules on both sides of leaves",
            "Pustules may later turn dark and dry",
            "Heavy infection leads to yellowing and drying of leaves"
        ],
        "hi": [
            "पत्तियों के दोनों तरफ लाल-भूरे, पाउडर जैसे फफोले (पुस्त्यूल) दिखाई देते हैं",
            "बाद में ये फफोले काले और सूखे हो सकते हैं",
            "ज़्यादा प्रकोप में पत्तियाँ पीली पड़कर सूखने लगती हैं"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Puccinia sorghi, spreading through wind-borne spores.",
        "hi": "यह पुस्सीनिया सॉरगी नामक फफूंद से होने वाला रोग है, जिसकी बीजाणु हवा द्वारा फैलते हैं।"
    },
    "treatment": {
        "en": [
            "Grow rust-resistant corn hybrids where available",
            "Monitor crop during humid weather for early pustule development",
            "Use fungicides if infection is severe and recommended by local experts"
        ],
        "hi": [
            "जहाँ उपलब्ध हों, रस्ट-रोधी मक्का की किस्में लगाएँ",
            "नमी वाले मौसम में फफोलों के शुरुआती लक्षणों के लिए फसल की निगरानी करें",
            "संक्रमण ज्यादा होने पर स्थानीय कृषि विशेषज्ञ की सलाह से दवा का छिड़काव करें"
        ]
    }
},

"Corn___Northern_Leaf_Blight": {
    "display_name": {
        "en": "Corn – Northern Leaf Blight",
        "hi": "मक्का – नॉर्दर्न लीफ ब्लाइट"
    },
    "symptoms": {
        "en": [
            "Long, cigar-shaped gray-green to tan lesions on leaves",
            "Lesions may merge and form large dead areas on the leaf",
            "Severe infection leads to early leaf drying and reduced grain yield"
        ],
        "hi": [
            "पत्तियों पर लंबी, सिगार जैसी धूसर-हरी से भूरे रंग की धारियाँ/धब्बे",
            "धब्बे आपस में मिलकर पत्ती का बड़ा हिस्सा सुखा सकते हैं",
            "गंभीर प्रकोप में पत्तियाँ समय से पहले सूख जाती हैं और दाने की उपज घट जाती है"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Exserohilum turcicum, favored by moderate temperature and high humidity.",
        "hi": "यह एक्सेरोहाइलम टर्किकम नामक फफूंद से होने वाला रोग है, जो मध्यम तापमान और अधिक नमी में तेजी से फैलता है।"
    },
    "treatment": {
        "en": [
            "Use resistant or tolerant corn hybrids if available",
            "Follow crop rotation and avoid continuous corn cropping in the same field",
            "Apply recommended fungicides at early stage of disease based on local agricultural advice"
        ],
        "hi": [
            "जहाँ संभव हो, रोग-रोधी या सहनशील मक्का की किस्में लगाएँ",
            "एक ही खेत में लगातार मक्का बोने की बजाय फसल चक्र (क्रॉप रोटेशन) अपनाएँ",
            "रोग की शुरुआती अवस्था में स्थानीय कृषि विशेषज्ञ की सलाह के अनुसार फफूंदनाशक दवा का छिड़काव करें"
        ]
    }
},

"Corn___healthy": {
    "display_name": {
        "en": "Corn – Healthy",
        "hi": "मक्का – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are uniformly green without lesions or spots",
            "Plants grow upright with strong stems",
            "Cobs and grains develop normally with good filling"
        ],
        "hi": [
            "पत्तियाँ समान रूप से हरी होती हैं, उन पर कोई दाग या छेद नहीं होता",
            "पौधे सीधे व मजबूत तनों के साथ बढ़ते हैं",
            "भुट्टे और दाने सामान्य रूप से अच्छे भराव के साथ विकसित होते हैं"
        ]
    },
    "causes": {
        "en": "No disease or major nutrient deficiency observed in the crop.",
        "hi": "फसल में किसी भी प्रकार के रोग या प्रमुख पोषक तत्व की कमी के लक्षण नहीं दिखाई दे रहे हैं।"
    },
    "treatment": {
        "en": [
            "Maintain balanced fertilization as per soil test or local recommendation",
            "Provide timely irrigation, especially at flowering and grain filling stage",
            "Regularly scout the field to detect any early signs of leaf spots, rust, or blight"
        ],
        "hi": [
            "मृदा परीक्षण या स्थानीय सलाह के अनुसार संतुलित खाद का उपयोग करें",
            "खासकर फूल आने और दाना भरने की अवस्था में समय पर सिंचाई करें",
            "पत्तों पर धब्बे, रस्ट या ब्लाइट के शुरुआती लक्षणों के लिए खेत की नियमित निगरानी करें"
        ]
    }
},

"Grape___Black_rot": {
    "display_name": {
        "en": "Grape – Black Rot",
        "hi": "अंगूर – ब्लैक रॉट रोग"
    },
    "symptoms": {
        "en": [
            "Small brown leaf spots with dark borders appear on leaves",
            "Infected berries shrivel, turn black, and become mummified",
            "Cankers may form on shoots and stems in severe infections"
        ],
        "hi": [
            "पत्तियों पर गहरे किनारों वाले छोटे भूरे धब्बे दिखाई देते हैं",
            "संक्रमित दाने सूखकर काले हो जाते हैं और सख्त (ममी जैसे) बन जाते हैं",
            "गंभीर प्रकोप में टहनियों और तनों पर भी घाव (कैंकर) बन सकते हैं"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Guignardia bidwellii, spreading in warm and wet conditions.",
        "hi": "यह ग्विग्नार्डिया बिडवेली नामक फफूंद से होने वाला रोग है, जो गर्म और नम मौसम में तेजी से फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove and destroy mummified fruits and infected leaves from the vineyard",
            "Prune vines properly to improve sunlight penetration and air circulation",
            "Apply preventive fungicides at early growth stages as per local guidelines"
        ],
        "hi": [
            "बेल से सूखे काले दाने (ममीफाइड फल) और संक्रमित पत्तियाँ एकत्र कर नष्ट कर दें",
            "अंगूर की बेलों की सही तरह छँटाई करें ताकि धूप और हवा अच्छी तरह पहुँच सके",
            "स्थानीय कृषि सलाह के अनुसार प्रारंभिक अवस्थाओं में फफूंदनाशक दवाओं का रोकथाम के लिए छिड़काव करें"
        ]
    }
},

"Grape___Esca_(Black_Measles)": {
    "display_name": {
        "en": "Grape – Esca (Black Measles)",
        "hi": "अंगूर – एस्का (ब्लैक मीज़ल्स) रोग"
    },
    "symptoms": {
        "en": [
            "Interveinal chlorosis and necrosis giving a tiger-stripe pattern on leaves",
            "Dark spots or streaks may appear on berries",
            "Progressive vine decline, with reduced vigor and yield over years"
        ],
        "hi": [
            "पत्तियों की नसों के बीच पीला और भूरा पड़ना, जिससे बाघ की धारियों जैसा पैटर्न दिखता है",
            "दाने पर काले धब्बे या लकीरें दिखाई दे सकती हैं",
            "समय के साथ बेल का कमजोर होना और उत्पादन में धीरे-धीरे कमी आना"
        ]
    },
    "causes": {
        "en": "Complex trunk disease caused by several wood-infecting fungi entering through wounds.",
        "hi": "यह तने की एक जटिल बीमारी है जो लकड़ी को संक्रमित करने वाले कई प्रकार के फफूंद के कारण होती है, जो आमतौर पर घावों से अंदर प्रवेश करते हैं।"
    },
    "treatment": {
        "en": [
            "Remove and destroy heavily affected arms or vines to slow down spread",
            "Avoid pruning in wet conditions and protect pruning cuts when possible",
            "Use healthy planting material and follow good vineyard sanitation practices"
        ],
        "hi": [
            "बहुत अधिक प्रभावित शाखाएँ या बेलों को काटकर नष्ट कर दें ताकि रोग का प्रसार धीमा हो सके",
            "बहुत नम मौसम में छँटाई करने से बचें और जहाँ संभव हो वहाँ कटाव वाले स्थानों की सुरक्षा करें",
            "स्वस्थ रोपण सामग्री का उपयोग करें और बाग में स्वच्छता व सही प्रबंधन बनाए रखें"
        ]
    }
},

"Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
    "display_name": {
        "en": "Grape – Leaf Blight (Isariopsis Leaf Spot)",
        "hi": "अंगूर – लीफ ब्लाइट (इसारियोप्सिस लीफ स्पॉट)"
    },
    "symptoms": {
        "en": [
            "Angular to irregular brown spots on grape leaves",
            "Spots may enlarge and cause leaf tissue to dry and fall out",
            "Severe infection can lead to premature leaf drop and weak vines"
        ],
        "hi": [
            "अंगूर की पत्तियों पर कोनेदार या अनियमित भूरे धब्बे दिखाई देते हैं",
            "धब्बे बड़े होकर पत्तों का ऊतक सुखा सकते हैं और जगह-जगह से गिरा सकते हैं",
            "अधिक प्रकोप की स्थिति में पत्तियाँ समय से पहले गिर जाती हैं और बेल कमजोर हो जाती है"
        ]
    },
    "causes": {
        "en": "Fungal leaf spot disease favored by high humidity and prolonged leaf wetness.",
        "hi": "यह एक पत्ती धब्बा फफूंद रोग है जो अधिक नमी और लंबे समय तक पत्तियों के गीले रहने पर फैलता है।"
    },
    "treatment": {
        "en": [
            "Collect and destroy infected leaves and fallen debris from the vineyard floor",
            "Ensure proper canopy management to improve air circulation and reduce humidity",
            "Use recommended fungicides if the disease continues to spread"
        ],
        "hi": [
            "संक्रमित पत्तियाँ और गिरे हुए पत्तों/अवशेषों को इकट्ठा कर खेत से बाहर नष्ट कर दें",
            "कैनोपी प्रबंधन (छँटाई आदि) करके हवा का संचार बढ़ाएँ और नमी कम रखें",
            "यदि रोग फैलना जारी रहे तो स्थानीय सलाह के अनुसार उपयुक्त फफूंदनाशक दवाओं का उपयोग करें"
        ]
    }
},

"Grape___healthy": {
    "display_name": {
        "en": "Grape – Healthy",
        "hi": "अंगूर – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are uniformly green without spots or discoloration",
            "Bunches of grapes develop normally with good size and color",
            "Shoots and vines show strong and vigorous growth"
        ],
        "hi": [
            "पत्तियाँ समान रूप से हरी होती हैं, उन पर धब्बे या रंग फीका पड़ने के लक्षण नहीं होते",
            "अंगूर के गुच्छे सामान्य रूप से अच्छे आकार और रंग के साथ विकसित होते हैं",
            "टहनियाँ और बेलें मजबूत व तेज़ी से बढ़ती दिखाई देती हैं"
        ]
    },
    "causes": {
        "en": "No disease, pest attack, or major nutrient deficiency is observed in the vineyard.",
        "hi": "बाग में किसी प्रकार की बीमारी, कीट प्रकोप या मुख्य पोषक तत्व की कमी के लक्षण नहीं दिखाई देते।"
    },
    "treatment": {
        "en": [
            "Continue proper pruning, training, and canopy management",
            "Maintain recommended schedule of irrigation and fertilization",
            "Regularly monitor vines for early signs of leaf spots, rots, or insect pests"
        ],
        "hi": [
            "सही छँटाई, बेलों की ट्रेनिंग और कैनोपी प्रबंधन जारी रखें",
            "सिंचाई और खाद का उपयोग अनुशंसित कार्यक्रम के अनुसार करते रहें",
            "पत्तों पर धब्बे, सड़न या कीटों के शुरुआती लक्षणों के लिए बेलों की नियमित निगरानी करें"
        ]
    }
},

"Orange___Haunglongbing_(Citrus_greening)": {
    "display_name": {
        "en": "Orange – Huanglongbing (Citrus Greening)",
        "hi": "संतरा – साइट्रस ग्रीनिंग (हुआंगलोंगबिंग) रोग"
    },
    "symptoms": {
        "en": [
            "Mottled yellowing of leaves with an irregular, asymmetric pattern",
            "Fruits remain small, misshapen, and have bitter taste",
            "Gradual decline of the tree with thinning canopy and poor yield"
        ],
        "hi": [
            "पत्तियों पर अनियमित, टेढ़ा-मेढ़ा पीलापन (मॉटलिंग) दिखाई देता है",
            "फल छोटे, टेढ़े-मेढ़े और स्वाद में कड़वे हो जाते हैं",
            "धीरे-धीरे पूरा पेड़ कमजोर पड़ जाता है, छत्र (कैनोपी) पतला हो जाता है और उपज कम हो जाती है"
        ]
    },
    "causes": {
        "en": "Serious bacterial disease caused by Candidatus Liberibacter, mainly spread by psyllid insect vectors.",
        "hi": "यह कैन्डिडेटस लाइबेरिबैक्टर नामक बैक्टीरिया से होने वाला गंभीर रोग है, जो मुख्य रूप से साइलिड कीटों के द्वारा फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove and destroy severely infected trees where recommended to stop spread",
            "Control psyllid vectors using integrated pest management (IPM) practices",
            "Use certified disease-free planting material and follow strict orchard sanitation"
        ],
        "hi": [
            "जहाँ सलाह दी जाए, वहाँ बहुत अधिक प्रभावित पेड़ों को जड़ सहित निकालकर नष्ट करें ताकि रोग न फैले",
            "साइलिड कीटों को नियंत्रित करने के लिए समन्वित कीट प्रबंधन (IPM) अपनाएँ",
            "रोग-मुक्त प्रमाणित पौधों का उपयोग करें और बाग में स्वच्छता एवं अच्छे प्रबंधन के नियमों का पालन करें"
        ]
    }
},

"Peach___Bacterial_spot": {
    "display_name": {
        "en": "Peach – Bacterial Spot",
        "hi": "आड़ू – बैक्टीरियल स्पॉट रोग"
    },
    "symptoms": {
        "en": [
            "Small dark spots with yellow halos appear on leaves",
            "Spots may fall out giving shot-hole appearance on leaves",
            "Fruits develop rough, pitted spots and may crack in severe cases"
        ],
        "hi": [
            "पत्तियों पर छोटे गहरे रंग के धब्बे बनते हैं जिनके चारों ओर पीला घेरा दिखाई देता है",
            "धब्बों का ऊपरी हिस्सा गिर जाने से पत्तियों में छेद (शॉट-होल जैसा लक्षण) बन जाता है",
            "फलों पर खुरदरे, गड्ढेदार धब्बे बनते हैं और गंभीर प्रकोप में फल फट भी सकते हैं"
        ]
    },
    "causes": {
        "en": "Bacterial disease caused by Xanthomonas species, favored by warm, wet, and windy conditions.",
        "hi": "यह ज़ैंथोमोनस प्रजाति के बैक्टीरिया से होने वाला रोग है, जो गर्म, नम और तेज हवा वाले मौसम में अधिक फैलता है।"
    },
    "treatment": {
        "en": [
            "Use resistant or tolerant peach varieties where available",
            "Avoid overhead irrigation and reduce leaf wetness duration",
            "Apply copper-based or other recommended bactericides according to local guidelines"
        ],
        "hi": [
            "जहाँ उपलब्ध हों, वहाँ रोग-रोधी या सहनशील आड़ू की किस्मों का चयन करें",
            "ऊपर से छिड़काव वाली सिंचाई (ओवरहेड इरिगेशन) से बचें और पत्तों को लंबे समय तक गीला न रहने दें",
            "स्थानीय कृषि विशेषज्ञ की सलाह के अनुसार कॉपर आधारित या अन्य उपयुक्त जीवाणुनाशक दवाओं का उपयोग करें"
        ]
    }
},

"Peach___healthy": {
    "display_name": {
        "en": "Peach – Healthy",
        "hi": "आड़ू – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are smooth, green, and free from spots or holes",
            "Fruits develop with normal size, color, and smooth skin",
            "Tree shows good vegetative growth and flowering"
        ],
        "hi": [
            "पत्तियाँ चिकनी, हरी और धब्बों या छेद से मुक्त होती हैं",
            "फल सामान्य आकार, रंग और चिकनी छाल के साथ विकसित होते हैं",
            "पेड़ की बढ़वार, शाखाओं का विकास और फूल आना सामान्य रूप से होता है"
        ]
    },
    "causes": {
        "en": "No visible disease or pest infestation; tree is under good management.",
        "hi": "पेड़ पर किसी रोग या कीट प्रकोप के लक्षण नहीं हैं और प्रबंधन अच्छा है।"
    },
    "treatment": {
        "en": [
            "Continue proper pruning to maintain open and airy canopy",
            "Provide balanced fertilizers based on soil test or local recommendation",
            "Inspect trees regularly for early symptoms of bacterial spot, leaf curl, or insect pests"
        ],
        "hi": [
            "पेड़ की नियमित छँटाई करते रहें ताकि कैनोपी खुली और हवादार बनी रहे",
            "मिट्टी की जाँच या स्थानीय सलाह के अनुसार संतुलित खाद और सूक्ष्म पोषक तत्व दें",
            "बै़क्टीरियल स्पॉट, लीफ कर्ल या कीट प्रकोप के शुरुआती लक्षणों के लिए पेड़ों का नियमित निरीक्षण करें"
        ]
    }
},

"Pepper,_bell___Bacterial_spot": {
    "display_name": {
        "en": "Pepper (Bell) – Bacterial Spot",
        "hi": "शिमला मिर्च – बैक्टीरियल स्पॉट रोग"
    },
    "symptoms": {
        "en": [
            "Small, water-soaked spots appear on leaves which later turn brown",
            "Shot-hole appearance may develop as dead tissue falls out",
            "Fruits show raised, rough, scabby spots that reduce market quality"
        ],
        "hi": [
            "पत्तियों पर छोटे, पानी से भीगे हुए धब्बे दिखाई देते हैं जो बाद में भूरे हो जाते हैं",
            "मरे हुए ऊतक गिरने से पत्तियों में छोटे-छोटे छेद बन सकते हैं",
            "फलों पर उभरे हुए, खुरदुरे, पपड़ी जैसे धब्बे बनते हैं जिससे बाजार में गुणवत्ता घट जाती है"
        ]
    },
    "causes": {
        "en": "Bacterial disease caused by Xanthomonas species, spreading through splashing water, tools, and infected seed.",
        "hi": "यह ज़ैंथोमोनस प्रजाति के बैक्टीरिया से होने वाला रोग है, जो पानी के छींटों, संक्रमित बीज और औज़ारों के माध्यम से फैलता है।"
    },
    "treatment": {
        "en": [
            "Use disease-free, certified seed and resistant varieties if available",
            "Avoid working in fields when foliage is wet to reduce spread",
            "Apply copper-based bactericides or other recommended chemicals as per local guidelines"
        ],
        "hi": [
            "रोग-मुक्त, प्रमाणित बीजों का उपयोग करें और जहाँ संभव हो, रोग-रोधी किस्में लगाएँ",
            "पत्तियाँ गीली हों तो खेत में अनावश्यक चलने-फिरने और कार्य से बचें ताकि रोग न फैले",
            "स्थानीय कृषि विशेषज्ञ की सलाह के अनुसार कॉपर आधारित जीवाणुनाशक या अन्य उपयुक्त दवाओं का छिड़काव करें"
        ]
    }
},

"Pepper,_bell___healthy": {
    "display_name": {
        "en": "Pepper (Bell) – Healthy",
        "hi": "शिमला मिर्च – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are dark green and firm with no spots or holes",
            "Plants show strong upright growth",
            "Fruits are smooth, shiny, and well-shaped"
        ],
        "hi": [
            "पत्तियाँ गहरे हरे रंग की और मजबूत होती हैं, उन पर कोई धब्बा या छेद नहीं होता",
            "पौधे सीधे और मज़बूत रूप से बढ़ते हैं",
            "फल चिकने, चमकदार और अच्छी आकृति के होते हैं"
        ]
    },
    "causes": {
        "en": "No disease or pest infestation is observed in the crop.",
        "hi": "फसल में किसी भी प्रकार का रोग या कीट प्रकोप नहीं देखा गया है।"
    },
    "treatment": {
        "en": [
            "Maintain proper irrigation and balanced fertilization",
            "Keep field clean and weed-free",
            "Continue monitoring for any early signs of disease or insect pests"
        ],
        "hi": [
            "सही सिंचाई और संतुलित खाद का उपयोग बनाए रखें",
            "खेत को साफ़ और खरपतवार रहित रखें",
            "रोग या कीट के शुरुआती लक्षणों की नियमित निगरानी करें"
        ]
    }
},

"Potato___Early_blight": {
    "display_name": {
        "en": "Potato – Early Blight",
        "hi": "आलू – अर्ली ब्लाइट रोग"
    },
    "symptoms": {
        "en": [
            "Brown spots with concentric rings on older leaves",
            "Yellowing around lesions followed by drying of leaves",
            "Dark lesions may appear on stems and tubers in severe cases"
        ],
        "hi": [
            "पुरानी पत्तियों पर गोल छल्लों जैसे भूरे धब्बे",
            "धब्बों के आसपास पीलापन और बाद में पत्तियों का सूखना",
            "गंभीर अवस्था में तने और कंद पर भी गहरे धब्बे बन सकते हैं"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Alternaria solani, favored by warm temperature and high humidity.",
        "hi": "यह रोग अल्टरनेरिया सोलानी नामक फफूंद से होता है, जो गर्म और नम वातावरण में अधिक फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove and destroy infected leaves and plant debris from the field",
            "Avoid excessive nitrogen fertilizer and water stress",
            "Apply preventive fungicides at early stage as recommended locally"
        ],
        "hi": [
            "संक्रमित पत्तियाँ और फसल के अवशेष खेत से निकालकर नष्ट करें",
            "अधिक नाइट्रोजन खाद और अत्यधिक सूखे/गीलेपन से बचें",
            "स्थानीय सलाह के अनुसार शुरुआती अवस्था में फफूंदनाशक का प्रयोग करें"
        ]
    }
},

"Potato___Late_blight": {
    "display_name": {
        "en": "Potato – Late Blight",
        "hi": "आलू – लेट ब्लाइट रोग"
    },
    "symptoms": {
        "en": [
            "Water-soaked, pale green to brown patches on leaves",
            "White fungal growth on underside of leaves during humid weather",
            "Tubers develop brown, firm rotting tissues"
        ],
        "hi": [
            "पत्तियों पर पानी से भीगे हुए हल्के हरे से भूरे धब्बे",
            "नमी वाले मौसम में पत्तियों के नीचे सफेद फफूंद उगना",
            "कंद के अंदर भूरे रंग की सख्त सड़न विकसित हो जाना"
        ]
    },
    "causes": {
        "en": "Oomycete disease caused by Phytophthora infestans, spreading rapidly in cool and wet climate.",
        "hi": "यह रोग फाइटोफ्थोरा इंफेस्टांस नामक जीव से होता है और ठंडे व नम मौसम में बहुत तेज़ी से फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove and completely destroy infected plants immediately",
            "Avoid overhead irrigation in cool, humid conditions",
            "Apply recommended fungicides at proper intervals"
        ],
        "hi": [
            "संक्रमित पौधों को तुरंत उखाड़कर नष्ट कर दें",
            "ठंडे और नम मौसम में ऊपर से पानी देने से बचें",
            "स्थानीय कृषि सलाह के अनुसार नियमित अंतराल पर दवा का छिड़काव करें"
        ]
    }
},

"Potato___healthy": {
    "display_name": {
        "en": "Potato – Healthy",
        "hi": "आलू – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are green without spots or curling",
            "Stems are firm and grow uniformly",
            "Tubers form well under the soil"
        ],
        "hi": [
            "पत्तियाँ हरी होती हैं और उन पर धब्बे या मुड़ाव नहीं होता",
            "तने मज़बूत और समान रूप से विकसित होते हैं",
            "मिट्टी के भीतर कंद अच्छे से बनते हैं"
        ]
    },
    "causes": {
        "en": "Plant is disease-free and growing under good conditions.",
        "hi": "पौधा रोगमुक्त है और अच्छे वातावरण में बढ़ रहा है।"
    },
    "treatment": {
        "en": [
            "Follow soil testing and balanced fertilization",
            "Irrigate at proper intervals and avoid waterlogging",
            "Inspect crop regularly for early symptoms of blight"
        ],
        "hi": [
            "मिट्टी की जाँच के अनुसार संतुलित खाद दें",
            "सही समय पर सिंचाई करें और जलभराव से बचें",
            "ब्लाइट के शुरुआती लक्षणों के लिए नियमित निरीक्षण करें"
        ]
    }
},

"Raspberry___healthy": {
    "display_name": {
        "en": "Raspberry – Healthy",
        "hi": "रसभरी – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are green and free from spots or discoloration",
            "Stems are strong and upright",
            "Fruits develop normally with good color and sweetness"
        ],
        "hi": [
            "पत्तियाँ हरी होती हैं और उन पर धब्बे या रंग परिवर्तन नहीं होता",
            "तने मज़बूत और सीधे होते हैं",
            "फल अच्छे रंग और मिठास के साथ सामान्य रूप से विकसित होते हैं"
        ]
    },
    "causes": {
        "en": "No disease, pest, or nutrient deficiency detected.",
        "hi": "कोई रोग, कीट या पोषक तत्व की कमी नहीं पाई गई।"
    },
    "treatment": {
        "en": [
            "Maintain proper pruning and trellising",
            "Provide adequate irrigation and nutrition",
            "Monitor regularly for pest or disease symptoms"
        ],
        "hi": [
            "सही तरीके से छँटाई और सहारा व्यवस्था बनाए रखें",
            "पर्याप्त सिंचाई और पोषण दें",
            "कीट या रोग के लक्षणों की नियमित निगरानी करें"
        ]
    }
},

"Soybean___healthy": {
    "display_name": {
        "en": "Soybean – Healthy",
        "hi": "सोयाबीन – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are uniformly green without any spots or yellowing",
            "Plants grow upright with healthy stems",
            "Pods develop properly with well-filled seeds"
        ],
        "hi": [
            "पत्तियाँ समान रूप से हरी होती हैं, उन पर कोई धब्बे या पीलापन नहीं होता",
            "पौधे मज़बूत तनों के साथ सीधे बढ़ते हैं",
            "फलियाँ (पॉड) सही तरह विकसित होती हैं और बीज अच्छे भराव के होते हैं"
        ]
    },
    "causes": {
        "en": "No disease or insect damage is observed in the crop.",
        "hi": "फसल में किसी प्रकार का रोग या कीट क्षति नहीं पाई गई है।"
    },
    "treatment": {
        "en": [
            "Maintain balanced nutrition based on soil test results",
            "Ensure timely irrigation and proper drainage",
            "Continue field scouting for early disease or pest detection"
        ],
        "hi": [
            "मिट्टी की जाँच के अनुसार संतुलित उर्वरकों का प्रयोग करें",
            "समय पर सिंचाई करें और उचित जल निकास बनाए रखें",
            "रोग या कीट के शुरुआती संकेतों के लिए खेत की नियमित निगरानी करें"
        ]
    }
},

"Squash___Powdery_mildew": {
    "display_name": {
        "en": "Squash – Powdery Mildew",
        "hi": "स्क्वैश – पाउडरी मिल्ड्यू रोग"
    },
    "symptoms": {
        "en": [
            "White, powdery fungal growth on both sides of leaves",
            "Leaves may yellow, dry, and die prematurely",
            "Reduced plant growth and lower fruit quality"
        ],
        "hi": [
            "पत्तियों के दोनों ओर सफेद पाउडर जैसा फफूंद दिखाई देता है",
            "पत्तियाँ पीली होकर समय से पहले सूख सकती हैं",
            "पौधे की बढ़वार धीमी होती है और फलों की गुणवत्ता घट जाती है"
        ]
    },
    "causes": {
        "en": "Fungal disease that thrives in warm, dry conditions with high humidity at night.",
        "hi": "यह फफूंद रोग गर्म और शुष्क दिन तथा रात में अधिक नमी होने पर तेजी से फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove infected leaves to reduce spread",
            "Improve air circulation by proper spacing",
            "Apply recommended fungicides or sulfur-based sprays"
        ],
        "hi": [
            "संक्रमित पत्तियाँ हटाकर प्रसार को कम करें",
            "पौधों की दूरी सही रखकर हवा का संचार बढ़ाएँ",
            "स्थानीय सलाह के अनुसार फफूंदनाशक या गंधक-आधारित दवाओं का छिड़काव करें"
        ]
    }
},

"Strawberry___Leaf_scorch": {
    "display_name": {
        "en": "Strawberry – Leaf Scorch",
        "hi": "स्ट्रॉबेरी – लीफ स्कॉर्च रोग"
    },
    "symptoms": {
        "en": [
            "Purple to brown spots on leaves with scorched appearance",
            "Leaf edges may curl and dry",
            "Severe infection weakens the whole plant"
        ],
        "hi": [
            "पत्तियों पर बैंगनी से भूरे रंग के झुलसे हुए जैसे धब्बे",
            "पत्तियों के किनारे मुड़कर सूख सकते हैं",
            "गंभीर संक्रमण पूरे पौधे को कमजोर कर देता है"
        ]
    },
    "causes": {
        "en": "Fungal disease favored by warm and humid conditions.",
        "hi": "यह फफूंद जनित रोग गर्म और नम वातावरण में अधिक फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove infected leaves and plant debris",
            "Avoid overcrowding and ensure good air circulation",
            "Use fungicides if infection is severe"
        ],
        "hi": [
            "संक्रमित पत्तियाँ और अवशेष हटाएँ",
            "पौधों में अधिक घनत्व से बचें और हवा का अच्छा संचार रखें",
            "गंभीर स्थिति में फफूंदनाशक दवाओं का उपयोग करें"
        ]
    }
},

"Strawberry___healthy": {
    "display_name": {
        "en": "Strawberry – Healthy",
        "hi": "स्ट्रॉबेरी – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are fresh green without spots or scorch",
            "Plants produce flowers and fruits normally",
            "Fruits are well-sized with good color and taste"
        ],
        "hi": [
            "पत्तियाँ ताज़ा हरी होती हैं और उन पर कोई धब्बे या झुलसा नहीं होता",
            "पौधे सामान्य रूप से फूल और फल देते हैं",
            "फल अच्छे आकार, रंग और स्वाद के होते हैं"
        ]
    },
    "causes": {
        "en": "Plants are healthy and properly managed.",
        "hi": "पौधे स्वस्थ हैं और सही तरीके से प्रबंधित किए जा रहे हैं।"
    },
    "treatment": {
        "en": [
            "Maintain proper mulching and irrigation",
            "Provide recommended fertilizers at transplanting and fruiting",
            "Inspect plants regularly for early disease symptoms"
        ],
        "hi": [
            "मल्चिंग और सिंचाई सही ढंग से करें",
            "रोपाई और फल बनने के समय अनुशंसित खाद दें",
            "रोग के शुरुआती लक्षणों के लिए निरीक्षण करते रहें"
        ]
    }
},

"Tomato___Bacterial_spot": {
    "display_name": {
        "en": "Tomato – Bacterial Spot",
        "hi": "टमाटर – बैक्टीरियल स्पॉट रोग"
    },
    "symptoms": {
        "en": [
            "Small water-soaked spots on leaves that turn brown",
            "Shot-hole appearance when infected tissue falls out",
            "Raised, scabby lesions on fruits"
        ],
        "hi": [
            "पत्तियों पर छोटे, पानी से भीगे हुए धब्बे जो बाद में भूरे हो जाते हैं",
            "संक्रमित भाग गिरने से पत्तियों में छेद जैसा दिखाई देना",
            "फलों पर उभरे हुए, खुरदुरे और पपड़ी जैसे धब्बे"
        ]
    },
    "causes": {
        "en": "Bacterial disease caused by Xanthomonas species, spread by water splashes and handling.",
        "hi": "यह ज़ैंथोमोनस बैक्टीरिया से होने वाला रोग है, जो पानी के छींटों और हाथों से फैलता है।"
    },
    "treatment": {
        "en": [
            "Use certified disease-free seed",
            "Avoid working when plants are wet",
            "Apply copper-based sprays as per recommendations"
        ],
        "hi": [
            "प्रमाणित रोग-मुक्त बीजों का उपयोग करें",
            "पौधे गीले हों तो खेत में काम करने से बचें",
            "अनुशंसा अनुसार कॉपर आधारित दवाओं का छिड़काव करें"
        ]
    }
},


"Tomato___Early_blight": {
    "display_name": {
        "en": "Tomato – Early Blight",
        "hi": "टमाटर – अर्ली ब्लाइट रोग"
    },
    "symptoms": {
        "en": [
            "Brown spots with concentric rings on older leaves",
            "Yellowing around affected area followed by leaf drop",
            "Dark lesions on stems and fruits in severe cases"
        ],
        "hi": [
            "पुरानी पत्तियों पर गोल छल्लों जैसे भूरे धब्बे",
            "संक्रमित भाग के चारों ओर पीलापन और पत्तियों का गिरना",
            "गंभीर अवस्था में तने और फलों पर भी गहरे धब्बे"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Alternaria solani, common in warm and humid environments.",
        "hi": "यह रोग अल्टरनेरिया सोलानी नामक फफूंद से होता है, जो गर्म और नम मौसम में तेजी से फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove and destroy infected leaves",
            "Avoid overhead irrigation",
            "Apply fungicide regularly as per agricultural advice"
        ],
        "hi": [
            "संक्रमित पत्तियाँ हटाकर नष्ट करें",
            "ऊपर से पानी देने (ओवरहेड सिंचाई) से बचें",
            "कृषि विशेषज्ञ की सलाह अनुसार नियमित दवा छिड़काव करें"
        ]
    }
},

"Tomato___Late_blight": {
    "display_name": {
        "en": "Tomato – Late Blight",
        "hi": "टमाटर – लेट ब्लाइट रोग"
    },
    "symptoms": {
        "en": [
            "Water-soaked gray-green patches on leaves",
            "White mold growth under leaves in humid weather",
            "Firm brown spots develop on fruits"
        ],
        "hi": [
            "पत्तियों पर पानी से भीगे हल्के हरे या स्लेटी धब्बे",
            "नमी वाले मौसम में पत्तों के नीचे सफेद फफूंद उगना",
            "फलों पर सख्त भूरे धब्बे बनना"
        ]
    },
    "causes": {
        "en": "Oomycete disease caused by Phytophthora infestans, spreading rapidly in cool and wet climate.",
        "hi": "यह रोग फाइटोफ्थोरा इंफेस्टांस नामक जीव से होता है और ठंडे तथा नम मौसम में तेजी से फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove and destroy infected plants immediately",
            "Ensure proper field drainage",
            "Use recommended fungicides timely"
        ],
        "hi": [
            "संक्रमित पौधों को तुरंत उखाड़कर नष्ट करें",
            "खेत में जलनिकास की सही व्यवस्था करें",
            "समय पर अनुशंसित फफूंदनाशक दवा का उपयोग करें"
        ]
    }
},

"Tomato___Leaf_Mold": {
    "display_name": {
        "en": "Tomato – Leaf Mold",
        "hi": "टमाटर – लीफ मोल्ड रोग"
    },
    "symptoms": {
        "en": [
            "Yellow spots on upper side of leaves",
            "Olive-green mold on underside",
            "Leaves curl and dry in severe cases"
        ],
        "hi": [
            "पत्तियों की ऊपरी सतह पर पीले धब्बे",
            "निचली सतह पर जैतूनी रंग का फफूंद",
            "गंभीर स्थिति में पत्तियाँ मुड़कर सूख जाती हैं"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Passalora fulva encouraged by high humidity and low airflow.",
        "hi": "यह फफूंद जनित रोग अधिक नमी और कम हवा के संचार में फैलता है।"
    },
    "treatment": {
        "en": [
            "Improve greenhouse ventilation",
            "Reduce humidity level",
            "Apply fungicide if disease persists"
        ],
        "hi": [
            "ग्रीनहाउस या खेत में हवा की व्यवस्था सुधारें",
            "नमी का स्तर कम रखें",
            "ज़रूरत पड़ने पर फफूंदनाशक दवा का उपयोग करें"
        ]
    }
},

"Tomato___Septoria_leaf_spot": {
    "display_name": {
        "en": "Tomato – Septoria Leaf Spot",
        "hi": "टमाटर – सेप्टोरिया लीफ स्पॉट"
    },
    "symptoms": {
        "en": [
            "Small circular spots with dark edges on lower leaves",
            "Yellowing of infected leaves",
            "Severe leaf drop in advanced stages"
        ],
        "hi": [
            "नीचे की पत्तियों पर गहरे किनारों वाले छोटे गोल धब्बे",
            "संक्रमित पत्तियों का पीला पड़ना",
            "उन्नत स्थिति में पत्तियों का भारी गिराव"
        ]
    },
    "causes": {
        "en": "Fungal disease caused by Septoria lycopersici, thriving in wet foliage conditions.",
        "hi": "यह सेप्टोरिया लाइकोपर्सिसी नामक फफूंद से होता है और गीली पत्तियों में अधिक फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove infected leaves",
            "Avoid splashing water on foliage",
            "Apply recommended fungicides"
        ],
        "hi": [
            "संक्रमित पत्तियाँ हटा दें",
            "पत्तियों पर पानी के छींटे पड़ने से बचाएँ",
            "अनुशंसित फफूंदनाशक का प्रयोग करें"
        ]
    }
},

"Tomato___Spider_mites Two-spotted_spider_mite": {
    "display_name": {
        "en": "Tomato – Two-Spotted Spider Mite",
        "hi": "टमाटर – दो धब्बों वाला स्पाइडर माइट"
    },
    "symptoms": {
        "en": [
            "Tiny yellow or white specks on leaves",
            "Fine webbing on underside of leaves",
            "Leaves turn bronze and dry under heavy infestation"
        ],
        "hi": [
            "पत्तियों पर छोटे पीले या सफेद बिंदु",
            "पत्तियों की निचली सतह पर जाले जैसा जाल",
            "अधिक प्रकोप में पत्तियाँ कांसे रंग की होकर सूख जाती हैं"
        ]
    },
    "causes": {
        "en": "Infestation by spider mites feeding on plant sap, common in hot, dry conditions.",
        "hi": "यह गर्म और शुष्क मौसम में पनपने वाले माइट्स द्वारा रस चूसने के कारण होता है।"
    },
    "treatment": {
        "en": [
            "Wash leaves with water to reduce mite population",
            "Use insecticidal soap or recommended miticide",
            "Encourage natural predators like lady beetles"
        ],
        "hi": [
            "पत्तियों पर पानी छिड़ककर माइट्स की संख्या कम करें",
            "कीटनाशक साबुन या सुझाए गए माइटनाशी दवा का प्रयोग करें",
            "लेडीबर्ड जैसे प्राकृतिक शत्रुओं को बढ़ावा दें"
        ]
    }
},

"Tomato___Target_Spot": {
    "display_name": {
        "en": "Tomato – Target Spot",
        "hi": "टमाटर – टार्गेट स्पॉट रोग"
    },
    "symptoms": {
        "en": [
            "Brown target-like spots with concentric rings on leaves",
            "Spots may appear on stems and fruits as well",
            "Severe infection causes yellowing and dropping of leaves"
        ],
        "hi": [
            "पत्तियों पर गोल छल्लों जैसे भूरे धब्बे",
            "धब्बे तने और फलों पर भी दिखाई दे सकते हैं",
            "गंभीर स्थिति में पत्तियाँ पीली होकर गिर जाती हैं"
        ]
    },
    "causes": {
        "en": "Fungal disease commonly caused by Corynespora cassiicola, favored by warm and humid weather.",
        "hi": "यह रोग सामान्यतः कोराइनस्पोरा कासीकॉला नामक फफूंद से होता है और गर्म तथा नम मौसम में तेजी से फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove infected leaves from the field",
            "Maintain proper spacing and airflow between plants",
            "Use recommended fungicides as per local agricultural advice"
        ],
        "hi": [
            "खेत से संक्रमित पत्तियाँ हटा दें",
            "पौधों के बीच उचित दूरी और हवा का संचार बनाए रखें",
            "स्थानीय कृषि विशेषज्ञ की सलाह के अनुसार फफूंदनाशक दवाओं का प्रयोग करें"
        ]
    }
},

"Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
    "display_name": {
        "en": "Tomato – Yellow Leaf Curl Virus",
        "hi": "टमाटर – पीला पत्ता मुड़ वायरस"
    },
    "symptoms": {
        "en": [
            "Leaves curl upward and turn yellow",
            "Plant growth becomes stunted",
            "Very few or no fruits develop on infected plants"
        ],
        "hi": [
            "पत्तियाँ ऊपर की ओर मुड़ जाती हैं और पीली पड़ जाती हैं",
            "पौधे की बढ़वार रुक जाती है या बहुत धीमी हो जाती है",
            "संक्रमित पौधों पर बहुत कम या बिल्कुल फल नहीं लगते"
        ]
    },
    "causes": {
        "en": "Viral disease transmitted by whiteflies.",
        "hi": "यह रोग सफेद मक्खी (व्हाइटफ्लाई) द्वारा फैलने वाला वायरस है।"
    },
    "treatment": {
        "en": [
            "Remove and destroy infected plants immediately",
            "Control whiteflies using yellow sticky traps or insecticides",
            "Grow resistant tomato varieties if available"
        ],
        "hi": [
            "संक्रमित पौधों को तुरंत हटा कर नष्ट कर दें",
            "पीली चिपचिपी ट्रैप या कीटनाशक से सफेद मक्खी को नियंत्रित करें",
            "जहाँ उपलब्ध हो, रोग-रोधी किस्मों की खेती करें"
        ]
    }
},

"Tomato___Tomato_mosaic_virus": {
    "display_name": {
        "en": "Tomato – Mosaic Virus",
        "hi": "टमाटर – मोज़ेक वायरस"
    },
    "symptoms": {
        "en": [
            "Light and dark green mosaic pattern on leaves",
            "Leaves become narrow, distorted, and wrinkled",
            "Overall plant growth is reduced"
        ],
        "hi": [
            "पत्तियों पर हल्के व गहरे हरे रंग का मोज़ेक जैसा पैटर्न",
            "पत्तियाँ संकरी, मुड़ी हुई और सिकुड़ी हुई हो जाती हैं",
            "पूरे पौधे की वृद्धि रुक जाती है"
        ]
    },
    "causes": {
        "en": "Virus spread through infected tools, hands, and seeds.",
        "hi": "यह वायरस संक्रमित औज़ारों, हाथों और बीजों के माध्यम से फैलता है।"
    },
    "treatment": {
        "en": [
            "Remove infected plants",
            "Disinfect tools after handling plants",
            "Use certified virus-free seed"
        ],
        "hi": [
            "संक्रमित पौधों को हटा दें",
            "काम करने के बाद औज़ारों को कीटाणुरहित करें",
            "प्रमाणित रोग-मुक्त बीजों का उपयोग करें"
        ]
    }
},

"Tomato___healthy": {
    "display_name": {
        "en": "Tomato – Healthy",
        "hi": "टमाटर – स्वस्थ"
    },
    "symptoms": {
        "en": [
            "Leaves are green without curling or spots",
            "Plants grow normally with strong stems",
            "Fruits develop with normal size, color, and taste"
        ],
        "hi": [
            "पत्तियाँ हरी होती हैं और उन पर न धब्बे होते हैं न मुड़ाव",
            "पौधे मज़बूत तनों के साथ सामान्य रूप से बढ़ते हैं",
            "फल सामान्य आकार, रंग और स्वाद के साथ विकसित होते हैं"
        ]
    },
    "causes": {
        "en": "Plant is healthy with no disease or nutrient deficiency.",
        "hi": "पौधा पूरी तरह स्वस्थ है और उसमें किसी रोग या पोषक तत्व की कमी नहीं है।"
    },
    "treatment": {
        "en": [
            "Maintain regular watering and nutrient supply",
            "Support plants using stakes or trellis",
            "Inspect regularly to detect early disease and pest infestation"
        ],
        "hi": [
            "नियमित सिंचाई और पोषण देते रहें",
            "पौधों को सहारे (स्टेक या ट्रेलिस) से सहारा दें",
            "रोग व कीट के शुरुआती लक्षणों के लिए नियमित निरीक्षण करें"
        ]
    }
}


}


# # ---------- PATH SETUP ----------

# Directory where main.py exists
working_dir = os.path.dirname(os.path.abspath(__file__))

# ✅ Model path (must exist here)
model_path = os.path.join(working_dir, "model", "crop_disease_detection_model.h5")

# ✅ Class mapping path (must exist here)
class_indices_path = os.path.join(working_dir, "model", "class_indices.json")


# ---------- LOAD MODEL ----------

@st.cache_resource
def load_model_cached():
    return tf.keras.models.load_model(model_path)

model = load_model_cached()


# ---------- LOAD CLASS INDICES ----------

with open(class_indices_path, "r") as f:
    class_indices = json.load(f)  # class name -> index

# Reverse mapping: index -> class name
index_to_class = {int(v): k for k, v in class_indices.items()}


# ---------- IMAGE PREPROCESSING ----------

def load_and_preprocess_image(image, target_size=(224, 224)):
    image = image.convert("RGB")  # ensure 3 channels
    image = image.resize(target_size)

    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array.astype("float32") / 255.0

    return img_array


# ---------- PREDICTION FUNCTION ----------

def predict_image_class(model, image):
    preprocessed = load_and_preprocess_image(image)
    predictions = model.predict(preprocessed)

    predicted_class_index = int(np.argmax(predictions, axis=1)[0])
    predicted_class_name = index_to_class[predicted_class_index]

    return predicted_class_name


# ---------- STREAMLIT UI ----------

st.title("🌿 Crop Disease Classifier")

uploaded_image = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    image = Image.open(uploaded_image)

    col1, col2 = st.columns(2)

    with col1:
        resized_img = image.resize((200, 200))
        st.image(resized_img, caption="Uploaded Image")

    with col2:
        # 🔘 Button: sirf prediction nikalta hai + session_state me store karta hai
        if st.button("Classify"):
            # 🔹 Get prediction from model
            prediction = predict_image_class(model, image)

            # 🔹 Save prediction in session_state (taaki Hindi/English change pe na ude)
            st.session_state["prediction"] = prediction

            # 🔹 Show prediction once
            st.success(f"✅ Prediction: {prediction.replace('___', ' - ')}")

        # 🔹 Agar koi prediction stored hai, to uski detailed info dikhao
        if st.session_state["prediction"] is not None:
            prediction = st.session_state["prediction"]

            # 🔹 Fetch detailed info from DISEASE_INFO
            info = DISEASE_INFO.get(prediction)

            if not isinstance(info, dict):
                st.info("ℹ️ Detailed cause & solution for this disease is not added yet.")
            else:
                # Language toggle (ye button se independent hai)
                lang = st.radio(
                    "Language / भाषा चुनें:",
                    ("English", "हिन्दी"),
                    horizontal=True,
                    key="lang_choice"  # important: key add kiya hai
                )
                lang_key = "en" if lang == "English" else "hi"

                # 🏷️ Disease name
                display_name = info.get("display_name", {}).get(lang_key, prediction.replace("___", " - "))
                st.markdown("### 🏷️ Disease / रोग का नाम")
                st.write(display_name)

                # 🔍 Symptoms
                symptoms = info.get("symptoms", {}).get(lang_key)
                if symptoms:
                    st.markdown("### 🔍 Symptoms (लक्षण)")
                    for s in symptoms:
                        st.write(f"- {s}")

                # 🦠 Causes
                causes_text = info.get("causes", {}).get(lang_key)
                if causes_text:
                    st.markdown("### 🦠 Cause (कारण)")
                    st.write(causes_text)
                else:
                    st.info("Cause (कारण) is not defined for this disease.")

                # 💊 Treatment / Management
                treatment_list = info.get("treatment", {}).get(lang_key)
                if treatment_list:
                    st.markdown("### 💊 Suggested Management (उपचार)")
                    for t in treatment_list:
                        st.write(f"- {t}")
                else:
                    st.info("Solution (उपचार) is not defined for this disease.")
