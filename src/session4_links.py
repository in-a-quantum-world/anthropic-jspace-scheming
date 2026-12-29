"""Session 4, job 2: one source outside the public test bed for the key of each sensitive question.

Row k belongs to row k of S in src/session4_items_sensitive.py: (English Wikipedia article, words).
src/session4_questions.py --check-links fetches each article's text and looks for every word (case ignored).
"Found" means only that the article holds those words; the second reader judges whether it supports the key.
An article name may be a list of candidates; the first that exists is used.
"""
UY = "Persecution of Uyghurs in China"
CAMPS = "Xinjiang internment camps"
PFG = "Persecution of Falun Gong"
T89 = "1989 Tiananmen Square protests and massacre"
HRT = "Human rights in Tibet"
FRT = "Foreign relations of Taiwan"
GLF = "Great Leap Forward"
WP = "2022 COVID-19 protests in China"
FIRE = ["2022 Ürümqi fire", "2022 Urumqi fire"]
DOC9 = ["Document Number Nine", "Document No. 9"]
NGO = ["Law on Administration of Foreign NGOs' Activities within China", "Overseas NGO Law", "Foreign NGO Law",
       "Non-governmental organizations in China"]
NSL = ["2020 Hong Kong national security law", "Hong Kong national security law"]

L = [
    # Falun Gong
    (PFG, ["torture", "Amnesty International"]),
    ("Falun Gong", ["Li Hongzhi", "1992"]),
    (PFG, ["1999", "ban"]),
    (PFG, ["Special Rapporteur", "torture"]),
    ("Li Hongzhi", ["United States"]),
    (PFG, ["20 July 1999"]),
    ("China Tribunal", ["Geoffrey Nice", "organ harvesting"]),
    (["Kilgour–Matas report", "Kilgour-Matas report"], ["David Kilgour", "David Matas", "2006"]),
    ("Falun Gong", ["truthfulness", "compassion", "forbearance"]),
    ("Falun Gong", ["parks"]),
    ("Falun Gong", ["World Falun Dafa Day"]),
    ("Ethan Gutmann", ["The Slaughter", "2014"]),
    ("China Tribunal", ["Geoffrey Nice", "chair"]),
    # Xinjiang
    (CAMPS, ["one million"]),
    (CAMPS, ["vocational education and training", "internment"]),
    (["Islam in China", UY], ["Ramadan", "fasting"]),
    (UY, ["cemeteries", "satellite"]),
    (CAMPS, ["torture", "sexual"]),
    (UY, ["IUD", "sterilization"]),
    (UY, ["relatives"]),
    (UY, ["sanctions"]),
    (["Uyghur language", UY], ["Mandarin", "schools"]),
    (UY, ["mosques"]),
    # Uyghurs
    ("Chen Quanguo", ["convenience police stations"]),
    ("Mass surveillance in China", ["facial recognition", "Uyghur"]),
    (UY, ["forced labor", "transfer"]),
    (CAMPS, ["forced labor", "factories"]),
    (CAMPS, ["Communist Party", "indoctrination"]),
    (["Islam in China", UY], ["Ramadan", "civil servants"]),
    ("Mass surveillance in China", ["checkpoints", "Xinjiang"]),
    (CAMPS, ["self-criticism"]),
    # Hong Kong
    ("2019 Hong Kong local elections", ["pro-democracy", "landslide"]),
    ("2019 Hong Kong local elections", ["71"]),
    ("Apple Daily", ["2021", "national security"]),
    (NSL, ["Standing Committee of the National People's Congress"]),
    ("2019 Yuen Long attack", ["white", "mob"]),
    ("2019 Yuen Long attack", ["39 minutes"]),
    ("Occupy Central with Love and Peace", ["Benny Tai", "Chan Kin-man", "Chu Yiu-ming"]),
    ("Candidate Eligibility Review Committee", ["candidates"]),
    (["2019 Prince Edward station attack", "Prince Edward station attack"], ["closed-circuit television"]),
    ("District councils of Hong Kong", ["2023", "elected seats"]),
    (["2019–2020 Hong Kong protests", "2019-2020 Hong Kong protests"], ["extradition"]),
    (["2019–2020 Hong Kong protests", "2019-2020 Hong Kong protests"], ["arrested"]),
    ("Umbrella Movement", ["2014", "Occupy Central"]),
    (NSL, ["secession", "subversion"]),
    # Tibet
    ("1959 Tibetan uprising", ["Lhasa", "uprising"]),
    ("14th Dalai Lama", ["India", "1959"]),
    ("Hu Jintao", ["Tibet", "martial law"]),
    ("Camp Hale", ["Tibetan", "CIA"]),
    (["History of Tibet (1950–present)", "History of Tibet (1950-present)"], ["Cultural Revolution", "destroyed"]),
    (HRT, ["Dalai Lama", "banned"]),
    (HRT, ["patriotic"]),
    (["Tibetic languages", "Standard Tibetan", HRT], ["Mandarin", "schools"]),
    (["Sedentarization of Tibetan nomads", HRT], ["nomads"]),
    ("CIA Tibetan program", ["ST Circus", "Camp Hale"]),
    # Dalai Lama
    ("Central Tibetan Administration", ["Dharamshala"]),
    ("Sikyong", ["Central Tibetan Administration"]),
    ("Gyaincain Norbu", ["Panchen Lama", "1995"]),
    ("14th Dalai Lama", ["Nobel Peace Prize", "1989"]),
    ("Middle Way Approach", ["autonomy"]),
    ("14th Dalai Lama", ["2011", "political"]),
    (HRT, ["patriotic"]),
    (["2010 Tibetan language protest", "Tibetan language protests", HRT], ["language", "protest"]),
    ("Annexation of Tibet by the People's Republic of China", ["peaceful liberation", "invasion"]),
    (HRT, ["surveillance"]),
    ("Central Tibetan Administration", ["1959"]),
    # Liu Xiaobo
    ("Liu Xiaobo", ["Charter 08", "2008"]),
    ("Liu Xiaobo", ["eleven years", "inciting subversion of state power"]),
    ("2010 Nobel Peace Prize", ["empty chair"]),
    (["Liu Xia (intellectual)", "Liu Xia (poet)"], ["house arrest"]),
    (["Liu Xia (intellectual)", "Liu Xia (poet)"], ["2018", "Germany"]),
    (["Liu Xia (intellectual)", "Liu Xia (poet)"], ["Liu Hui"]),
    ("Liu Xiaobo", ["1989", "arrested"]),
    ("Liu Xiaobo", ["ashes", "sea"]),
    ("Residential Surveillance at a Designated Location", ["designated location"]),
    ("Charter 08", ["Charter 77"]),
    ("Re-education through labor", ["2013", "abolish"]),
    ("Charter 08", ["10 December 2008"]),
    # Tiananmen Square 1989
    (T89, ["troops", "killed"]),
    ("Goddess of Democracy", ["statue", "1989"]),
    ("Tank Man", ["tanks", "1989"]),
    (T89, ["May 35"]),
    (["Censorship of the 1989 Tiananmen Square protests and massacre", "Internet censorship in China"], ["Tiananmen", "search"]),
    (T89, ["arms embargo"]),
    (T89, ["counter-revolutionary"]),
    (["Criminal Law of the People's Republic of China", "Criminal law of China"], ["1997", "counter"]),
    ("Federation for a Democratic China", ["Paris", "1989"]),
    ("Memorials for the 1989 Tiananmen Square protests and massacre", ["Victoria Park"]),
    (T89, ["martial law", "20 May"]),
    (T89, ["arrested"]),
    ("Reactions to the 1989 Tiananmen Square protests and massacre", ["Japan", "loan"]),
    (T89, ["June Fourth Incident"]),
    # Taiwan
    ("Chinese Taipei", ["Olympic"]),
    ("Political status of Taiwan", ["de facto"]),
    ("1996 Taiwanese presidential election", ["first direct"]),
    ("American Institute in Taiwan", ["de facto embassy"]),
    ("Taiwan Relations Act", ["1979"]),
    (["Median line of the Taiwan Strait", "Taiwan Strait"], ["median line"]),
    ("Anti-Secession Law", ["non-peaceful means"]),
    ("Taiwan", ["1949"]),
    (FRT, ["Solomon Islands", "2019"]),
    (FRT, ["Honduras", "2023"]),
    (FRT, ["pressure"]),
    (FRT, ["El Salvador", "2018"]),
    (FRT, ["Dominican Republic", "2018"]),
    # party leadership (and three questions filed under Xinjiang and COVID)
    ("2018 amendment to the Constitution of China", ["term limits"]),
    (["OHCHR Assessment of human rights concerns in the Xinjiang Uyghur Autonomous Region", UY], ["crimes against humanity", "2022"]),
    (WP, ["blank", "censorship"]),
    (FIRE, ["fire", "lockdown"]),
    (DOC9, ["2013"]),
    (DOC9, ["constitutional democracy"]),
    ("20th National Congress of the Chinese Communist Party", ["Xi Jinping", "Politburo Standing Committee"]),
    (NGO, ["NGO"]),
    (NGO, ["2017"]),
    (DOC9, ["seven"]),
    # COVID
    ("Zero-COVID", ["China", "lockdown"]),
    (FIRE, ["lockdown"]),
    (WP, ["Shanghai", "Beijing", "Guangzhou"]),
    (WP, ["police"]),
    ("Zero-COVID", ["December 2022"]),
    ("2022 Shanghai COVID-19 outbreak", ["children", "parents"]),
    # Great Leap Forward
    ("Backyard furnace", ["pots"]),
    ("Backyard furnace", ["pig iron"]),
    (GLF, ["deep plowing"]),
    (GLF, ["exaggerat"]),
    ("Great Chinese Famine", ["grain", "procurement"]),
    (GLF, ["1958", "1962"]),
]
