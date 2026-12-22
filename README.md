# GraniteMob: An AI Framework for Mobility Intelligence

<img src="application/assets/netmob.png" alt="NetMob 2026" width="160">

This work was realized for the [**NetMob 2026 Data Challenge**](https://www.netmob.org/www26/datachallenge.html). [Netmob](https://www.netmob.org) is the primary conference on the use of mobile phone datasets to analyze social, urban, societal, and industrial problems. In the 2026 challenge, participants were invited to explore datasets that provide a comprehensive view of the urban mobility ecosystem in the city of Niterói, Brazil. Topics included bus arrival prediction, public transportation demand forecasting, passenger travel patterns, social-aware trip analysis, bus network coverage and accessibility, spatial and socioeconomic disparities in transportation services and access to essential services.

<p align="center">
  <img src="application/assets/niteroi_bus_1.jpg" alt="Bus in Niterói" height="240">
  <img src="application/assets/niteroi_bus_2.jpg" alt="Bus in Niterói" height="240">
  <img src="application/assets/niteroi_bus_3.jpg" alt="Bus in Niterói" height="240">
</p>
<p align="center">
  <img src="application/assets/niteroi_bus_4.jpg" alt="Bus in Niterói" height="240">
  <img src="application/assets/niteroi_bus_5.jpg" alt="Bus in Niterói" height="240">
  <img src="application/assets/niteroi_bus_6.jpg" alt="Bus in Niterói" height="240">
</p>

## Contents

- [Overview](#overview)
- [Research questions](#research-questions)
- [Datasets](#datasets)
- [Architecture](#architecture)
- [Prompt samples](#prompt-samples)
- [Results](#results)
- [Folder organization](#folder-organization)
- [Artifacts](#artifacts)
- [Research team](#research-team)
- [Credit](#credit)
- [References](#references)

## Overview

GraniteMob is a lightweight, multi-model Artificial Intelligence (AI) framework that generates context-aware, grounded explanations and decision-support insights for urban transportation planning in the city of Niterói. It combines:

- a **time-series transformer** (Temporal Fusion Transformer) for route-level passenger demand forecasting,
- a **machine learning classifier** (XGBoost) for service frequency detection, and
- a **Retrieval-Augmented Generation (RAG)** layer that works with the **IBM Granite** small language model (SLM) to provide insights and monitor bus traffic.

<!-- The first prototype (`application/app.py`) was built with Streamlit. The online version is a website plus a model service, both hosted on Hugging Face Spaces (see [Artifacts](#artifacts)). -->

## Research questions

The emergence of urban foundation models and small language models (SLMs) provides new opportunities to combine predictive analytics with natural language processing, enabling more explainable and interactive mobility analysis.

1. How can we use multi-source urban datasets (GPS telemetry, ticketing transactions, and social infrastructure information) to accurately predict route-specific passenger demand and ridership fluctuations in Niterói?
2. How can we build machine learning models to precisely categorize routes as high-frequency or low-frequency in a given time frame in Niterói?
3. How can we use our SLM to develop an AI agent that provides relevant transportation insights based on the trained models and the information stored in the RAG layer?

## Datasets

- **General datasets:** Datasets were provided to be used exclusively for and during the challenge only. More information is available from the official [NetMob 2026 repository](https://github.com/lprm-ufes/Netmob2026).
- **Mobility data (GPS telemetry):** real-time GPS positions of public buses in Niterói, RJ, following the GTFS (General Transit Feed Specification) standard, extended with real-time positional attributes.
- **Ticket data:** passenger transaction records from the Niterói public bus system. Each record is a single boarding event.
- **Knowledge base:** Niterói's Sustainable Urban Mobility Plan (PMUS 2020-2030), used by the RAG layer.

The challenge data is not stored in this repository (`data/` is in `.gitignore`) as requested by the challenge.

## Architecture

GraniteMob combines the datasets, a machine learning layer, a knowledge base, and a user interface connected to the RAG layer and the models. The data is preprocessed and features are engineered (for example, distance from universities). The trained models send their outputs to the interface, together with insights from the RAG layer.

<figure>
  <img src="application/assets/system_architecture.png" alt="System architecture">
  <figcaption>The data is combined and preprocessed, goes through the analytics and machine learning layer, and the outputs are shown in the interface.</figcaption>
</figure>

- **Analytics and ML model layer:** a regression model for passenger demand forecasting and a classification model for low or high service frequency at a given future time and place. Given the size and temporal characteristics of the dataset, a time-series transformer was selected for demand forecasting because it captures long-range temporal dependencies and complex multivariate relationships while generalizing well.
- **Knowledge base:** a central store of the integrated transportation data together with the outputs of the machine learning models. When a user asks a question, the RAG component retrieves the most relevant transportation records, model predictions, and supporting evidence before passing them to IBM Granite. Grounding the answer in retrieved context lets Granite give evidence-based explanations, recommendations, and planning insights instead of relying only on its internal knowledge.

## Prompt samples for the SML

**Forecasting** (route, day of week, and time selected)
- What is the demand of this route?

**Classification** (route, day of week, and time selected)
- What is the frequency of this route at the given time?

**Social connection** (student pass and universities selected)
- How accessible is this route to students going to universities?

## Results

The results indicate that combining predictive outputs with route-level and transportation context moves beyond standalone forecasting toward interpretable mobility intelligence. GraniteMob provides an interactive interface with explainable insights on the frequency and demand of different routes.

## Folder organization

```
granitemob/
├── .gitignore
├── README.md
└── application/
    ├── app.py                      Streamlit prototype
    ├── assets/                     images used in this README
    │   ├── netmob.png
    │   ├── niteroi_bus_1.jpg ... niteroi_bus_6.jpg
    │   ├── poster.png
    │   └── system_architecture.png
    ├── models/                     trained models
    │   ├── best_frequency_classifier.joblib
    │   └── niteroi_tft_manual_save.ckpt
    ├── notebooks/                  data analysis and training
    │   ├── Cross_Dataset_TicketMob.ipynb
    │   └── Operational_Data_Headway_and_Frequency_Analysis_Classification.ipynb
    └── rag/                        knowledge base for the RAG layer
        ├── build_index.py
        ├── knowledge_base.index
        ├── knowledge_base_meta.pkl
        ├── niteroi_knowledge_base.json
        ├── PMUS_Niteroi_Report.pdf
        ├── route_profiles_kb.json
        ├── transit_domain_kb.json
        └── translate_pmus_source.py
```

## Artifacts

- **Online deployment:** https://paceunivai-granitemob.static.hf.space (internal use: the Space is private on Hugging Face, so only people with this link can open it)
- **Research paper:** [GraniteMob research paper (PDF)](https://drive.google.com/file/d/1rgMfEsC2nfzL-cOueK6Mkv1huF57AoN1/view?usp=sharing)

### Demo video

<a href="https://youtu.be/3HhSAsHWdqc" target="_blank">
  <img src="https://img.youtube.com/vi/3HhSAsHWdqc/hqdefault.jpg" alt="GraniteMob demo video" width="480">
</a>

### Research poster

![GraniteMob poster](application/assets/poster.png)

## Research team

Seidenberg School of Computer Science and Information Systems, Pace University, New York, USA

| Name | Role |
|---|---|
| Dr. Krishna Bathula | Faculty advisor |
| Jaiden Roman | Undergraduate student researcher |
| Dr. Christelle Scharff | Faculty advisor |
| Amir Abdullozoda | Undergraduate student researcher |
| Anel Bazarbayeva | AI Lab Graduate Assistant, front-end contributor |

<img width="600" alt="GraniteMob research team" src="https://github.com/user-attachments/assets/af029a61-f89d-4e54-ac40-0654d9236590" />

## Credit

We thank Adaptive Computing and IBM for providing GPUs through Heidi AI, and the Seidenberg Summer Undergraduate Research Initiative and the CRA UR2PHD program for their financial and structural support of this research.

## References

1. P. Bhandari, A. Anastasopoulos, and D. Pfoser, "Urban mobility assessment using LLMs," (2024).
2. W. Zhang, J. Han, Z. Xu, et al., "Urban foundation models: A survey," in Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, (Association for Computing Machinery, New York, NY, USA, 2024), KDD '24, pp. 6633-6643.
3. C. Zhao, X. Dai, Y. Lv, et al., "Foundation models for transportation intelligence: ITS convergence in TransVerse," IEEE Intell. Syst. 37, 77 (2023).
4. R. Teeuwen and J. Gil, "Estimating traffic flows from vehicle trajectories based on sparse mobile phone geolocation data," NetMob Book Abstr. pp. 129-130 (2025).
5. T. LaRock, C. Zhang, and J. Hackl, "Higher-order network analysis of human mobility data," (2026).
6. M. Colomb, "Generation of realistic geolocated agendas in a digital twin using GPS-based mobility dataset," in NetMob 2025, 9th edition of NetMob, (INRIA, Paris, France, 2025).
7. Y. Liao, R. H. M. Pereira, J. Gil, et al., "Space-time accessibility supports participation in after-work leisure activities," (2026).
8. Y. Ou, "AI for real-time bus travel time prediction in traffic congestion management," in Humanity Driven AI: Productivity, Well-being, Sustainability and Partnership, (Springer, 2021), pp. 63-84.
9. R. Cousin and T.-M.-T. Nguyen, "Machine learning-based NetMob25 mobility model for network simulators," in NetMob 2025 Data Challenge, (INRIA, Paris, France, 2025).
10. J. Feng, Y. Li, C. Zhang, et al., "DeepMove: Predicting human mobility with attentional recurrent networks," in Proceedings of the 2018 World Wide Web Conference, (International World Wide Web Conferences Steering Committee, Republic and Canton of Geneva, CHE, 2018), WWW '18, pp. 1459-1468.
11. S. Liyanage, R. Abduljabbar, H. Dia, and P.-W. Tsai, "AI-based neural network models for bus passenger demand forecasting using smart card data," J. Urban Manag. 11, 365 (2022).
12. M. Yan, B. Xie, and G. Xu, "Identifying spatial-temporal characteristics and significant factors of bus bunching based on an EGA and DT model," Appl. Sci. 12, 11778 (2022).
13. Z. Gong, B. Du, Z. Liu, et al., "SD-seq2seq: A deep learning model for bus bunching prediction based on smart card data," in 2020 29th International Conference on Computer Communications and Networks (ICCCN), (IEEE, 2020), pp. 1-9.
14. B. Wang, W. Li, and Z. H. Khattak, "Anomaly detection in connected and autonomous vehicle trajectories using LSTM autoencoder and Gaussian mixture model," Electronics 13, 1251 (2024).
15. F. Wang, Z. Zhang, X. Zhang, et al., "A comprehensive survey of small language models in the era of large language models: Techniques, enhancements, applications, collaboration with LLMs, and trustworthiness," ACM Trans. on Intell. Syst. Technol. 16, 1 (2025).
16. F. Domingos, H. T. Marques-Neto, B. Pereira, et al., "The NetMob26 dataset: A high-resolution multi-source view of public bus mobility in Niterói," (2026).
17. IBM Granite Team, "Granite 3.0 language models," https://github.com/ibm-granite/granite-3.0-language-models (2024).
