# GraniteMob: An AI Framework for Mobility Intelligence 🚌

This work was realized for the Netmob 2026 challenge. Netmob is the primary conference on the use of mobile phone datasets to analyze social, urban, societal, and industrial problems. In the 2026 challange, participants were invited to explore datasets that provided a comprehensive view of the urban mobility ecosystem in the city of Niterói and contribute original findings on topics such as real time vehicle tracking, bus stop arriving prediction, social-aware trip analysis, and more.

<img src="application/assets/netmob.png" alt="NetMob 2026" width="500">


## Overview 

GraniteMob is a lightweight Artificial Intelligence (AI), multi-model framework that generates context aware, grounded explanations and decision-support insights for urban transportation planning in the city of Niterói. Built using Streamlit, our platform employs a time-series transformer for route-level passenger demand forecasting, a machine learning classifier for service frequency detection, and a Retrieval-Augmented Generation (RAG) layer that collaborates with the IBM Granite Small Language Model (SLM) to proivde insights that city planners could use to monitor bus traffic.


## Research questions

The emergence of urban foundation models and small language models (SLM) provides new opportunities to combine predictive analytics with natural language reasoning, enabling more explainable and interactive mobility analysis.

- How can we utilize multi-source urban datasets (GPS telemetry, ticketing transaction, and social infastructure information) to accurately predict route-specific passanger demand and ridership fluctuations in the city of Niterói?
- How can we build machine learning models to precicely caterogize routes as high-frequency/low-frequency in a given timeframe in the city of Niterói?
- How can use our SLM model to develop an AI agent that provides relevant transportation insights based on the trained models and information stored in the RAG layer?


## Datasets

- General datasets: Available via the official NetMob 2026 GitHub repository at https://github.com/lprm-ufes/Netmob2026.
- Mobility Data: Contains real-time GPS telemetry of public buses operating in Niterói, RJ. The data follows the GTFS (General Transit Feed Specification) standard, extended with real-time positional attributes.
- Ticket Data: Contains passenger transaction records from the public bus system in Niterói, RJ. Each record represents a single boarding event.

  
## Architecture

The system architecture consists of our combined datasets, a machine learning layer, a knowledge base, and a user interace connected to the RAG and models. When integrated together, the data can be preprocessed and features can be engineered (ie. distance from Universities). Then we trained our machine learning models with that data, sending information from our models to the interface as long as insights from our RAG layer. 

<figure>
  <img src="application\assets\system_architecture.png" alt="System Architecture">
  <figcaption>The data is combined and preprocessed, before going through the analytics and machine learning layer, then displaying outputs through the interface. </figcaption>
</figure>

- The Analytical and ML Model layer predicts a regression problem, passenger demand forecasting, and a classification model for low/high traffic volume with respect to given future time and place. Considering the size and temporal characteristics of the dataset, a time series Transformer is selected for passenger demand forecasting due to its ability to capture longrange temporal dependencies and complex multivariate relationships while maintaining good generalization performance. 

- The Knowledge Base serves as a centralized repository that stores the integrated transportation data together with the outputs of the machine learning models. It provides structured contextual information for the RAG framework rather than functioning as a static database. When a user submits a query, the RAG componenet retrieves the most relevant transportation records, model predictions, and supporting evidence from the knowledge base before passing them to the IBM Granite SLM. The grounding of the retrieved context in results enables Granite to generate evidence-based explanations, recommendations, and planning insights instead of relying solely on its internal knowledge.


## Prompt samples

Forecasting (with route, day of week, and time selected)
- What is the demand of this route?

Classification (with route, day of week, and time selected)
- What is the frequency of this route at the given time?

Social Connection (with student pass and universities selected)
- How accessible is this route to students going to universities?


## Results

The results indicate that combining predictive outputs with route-level and transportation context can move beyond standalone forecasting toward interpretable mobility intelligence. Through our GraniteMob project, it was possible to create an interactable user-interface that allows for explainable insights for frequency and demand of different routes.


## Folder organization

```Organization
granitemob/
├── .gitignore
├── README.md
└── application/
    ├── assets/
    │   ├── netmob.png
    │   ├── poster.png
    │   └── system_architecture.png
    ├── models/
    │   ├── best_frequency_classifier.joblib
    │   └── niteroi_tft_manual_save.ckpt
    ├── notebooks/
    |   ├── Cross_Dataset_TicketMob.ipynb 
    │   └── Operational_Data_Headway_and_Frequency_Analysis_Classification.ipynb
    ├── rag/
    │   ├── build_index.py
    │   ├── knowledge_base.index
    │   ├── knowledge_base_meta.pkl
    │   ├── niteroi_knowledge_base.json
    │   ├── PMUS_Niteroi_Report.pdf
    │   ├── route_profiles_kb.json
    │   ├── transit_domain_kb.json
    │   └── translate_pmus_source.py
    └── app.py
```


## Artifacts

- **Online Deployment:** https://huggingface.co/spaces/paceunivai/granitemob
- **Research Paper:** [GraniteMob Research Paper (PDF)](https://drive.google.com/file/d/1rgMfEsC2nfzL-cOueK6Mkv1huF57AoN1/view?usp=sharing)


### Demo Video

<a href="https://youtu.be/ZteaP-bNqTs" target="_blank">
  <img src="https://img.youtube.com/vi/ZteaP-bNqTs/hqdefault.jpg" alt="GraniteMob Demo Video" width="520">
</a>


### Research Poster

![GraniteMob Poster](application/assets/poster.png)
## Research team

<table>
  <tr>
    <th> Dr. Christelle Scharff, Amir Abdullozoda, Jaiden Roman, and Dr. Krishna Bathula</th>
  </tr>
  <tr>
    <td><img width="600" alt="image" src="https://github.com/user-attachments/assets/af029a61-f89d-4e54-ac40-0654d9236590" /></td>
  </tr>
</table>


## Credit

We thank IBM for providing us with GPU through Heidi AI, and Seidenberg Summer Undergraduate Research Initiative and CRA UR2PHD program for their financial and structural support of this research. 


## References

1. P. Bhandari, A. Anastasopoulos, and D. Pfoser, “Urban mobility assessment using llms,” (2024).
2. W. Zhang, J. Han, Z. Xu, et al., “Urban foundation models: A survey,”
in Proceedings of the 30th ACM SIGKDD Conference on Knowledge
Discovery and Data Mining, (Association for Computing Machinery,
New York, NY, USA, 2024), KDD ’24, p. 6633–6643.
3. C. Zhao, X. Dai, Y. Lv, et al., “Foundation models for transportation
intelligence: Its convergence in transverse,” IEEE Intell. Syst. 37, 77
(2023).
4. R. Teeuwen and J. Gil, “Estimating traffic flows from vehicle trajectories
based on sparse mobile phone geolocation data,” NetMob Book Abstr.
pp. 129–130 (2025).
5. T. LaRock, C. Zhang, and J. Hackl, “Higher-order network analysis of
human mobility data,” (2026).
6. M. Colomb, “Generation of Realistic Geolocated Agendas in a Digital
Twin using GPS-based Mobility Dataset,” in NetMob 2025 - 9th edition
of NetMob, (INRIA, Paris, France, 2025).
7. Y. Liao, R. H. M. Pereira, J. Gil, et al., “Space-time accessibility supports
participation in after-work leisure activities,” (2026).
8. Y. Ou, “Ai for real-time bus travel time prediction in traffic congestion
management,” in Humanity Driven AI: Productivity, Well-being, Sustainability and Partnership, (Springer, 2021), pp. 63–84.
9. R. Cousin and T.-M.-T. Nguyen, “Machine Learning-Based Netmob25
Mobility Model for Network Simulators,” in NetMob 2025 Data Challenge, (INRIA, Paris, France, 2025).
10. J. Feng, Y. Li, C. Zhang, et al., “Deepmove: Predicting human mobility
with attentional recurrent networks,” in Proceedings of the 2018 World
Wide Web Conference, (International World Wide Web Conferences
Steering Committee, Republic and Canton of Geneva, CHE, 2018),
WWW ’18, p. 1459–1468.
11. S. Liyanage, R. Abduljabbar, H. Dia, and P.-W. Tsai, “Ai-based neural
network models for bus passenger demand forecasting using smart
card data,” J. Urban Manag. 11, 365 (2022).
12. M. Yan, B. Xie, and G. Xu, “Identifying spatial–temporal characteristics
and significant factors of bus bunching based on an ega and dt model,”
Appl. Sci. 12, 11778 (2022).
13. Z. Gong, B. Du, Z. Liu, et al., “Sd-seq2seq: a deep learning model
for bus bunching prediction based on smart card data,” in 2020 29th
International Conference on Computer Communications and Networks
(ICCCN), (IEEE, 2020), pp. 1–9.
14. B. Wang, W. Li, and Z. H. Khattak, “Anomaly detection in connected and
autonomous vehicle trajectories using lstm autoencoder and gaussian
mixture model,” Electronics 13, 1251 (2024).
15. F. Wang, Z. Zhang, X. Zhang, et al., “A comprehensive survey of small
language models in the era of large language models: Techniques, enhancements, applications, collaboration with llms, and trustworthiness,”
ACM Trans. on Intell. Syst. Technol. 16, 1 (2025).
16. F. Domingos, H. T. Marques-Neto, B. Pereira, et al., “The netmob26
dataset: A high-resolution multi-source view of public bus mobility in
niterói,” (2026).
17. I. Granite Team, “Granite 3.0 language models,” URL: https://github.
com/ibm-granite/granite-3.0-language-models (2024).
