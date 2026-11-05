# GraniteMob: An AI Framework for Mobility Intelligence

// Need to be nicely organized. Add some emoji for fun. Example of a good github is https://github.com/lprm-ufes/Netmob2026

// All files need to have good names even the images, papers etc. 

This work was realized for the Netmob 2026 challenge. Netmob is the primary conference on the use of mobile phone datasets to analyze social, urban, societal, and industrial problems. In the 2026 challange, participants were invited to explore datasets that provided a comprehensive view of the urban mobility ecosystem in the city of Niterói and contribute original findings on topics such as real time vehicle tracking, bus stop arriving prediction, social-aware trip analysis, and more.

small logo of netmob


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
  <img src="assets\system_architecture.png" alt="System Architecture">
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

## Folder organization

// Need to organize and rename the files for now it is not organized and the names can be improved
// The code will be added at the end

## Artifacts

* online deployment (with a password for internal use) - I asked Anel to look into this as she already deployed our model on azure
* video of granitemob (integrate inline and not to big) - link to video in Youtube for paceailab such that it will not disappear
* link to the paper - Link to pdf in Google Drive
* poster as a picture 

## Research team

## Credit

## References

