import streamlit as st
import pandas as pd
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from pytorch_forecasting import TemporalFusionTransformer
import joblib
import datetime
import faiss
import pickle
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Mobility Intelligence Hub", 
    page_icon="🚇",
    layout="wide"
)

# Router Setup
def detect_query_type(query):
    q = query.lower()
    regression_words = ["demand", "passenger", "ridership", "forecast", "how many", "predicted passengers"]
    classification_words = ["frequency", "low frequency", "high frequency", "service class", "classification", "headway class"]
    
    regression_match = any(word in q for word in regression_words)
    classification_match = any(word in q for word in classification_words)

    if regression_match and classification_match: return "both"
    if classification_match: return "classification"
    if regression_match: return "regression"
    return "both"

@st.cache_resource
def load_knowledge_base():
    # Load the embedding model
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    # Load the FAISS search index
    index = faiss.read_index("application/rag/knowledge_base.index")
    # Load the text metadata
    with open("application/rag/knowledge_base_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    return embedder, index, meta

embedder, kb_index, kb_meta = load_knowledge_base()

# Model Setup
@st.cache_resource
def load_frequency_classifier():
    return joblib.load("application/models/best_frequency_classifier.joblib")

@st.cache_resource
def load_tft_model():
    checkpoint_path = "application/models/niteroi_tft_manual_save.ckpt"
    tft = TemporalFusionTransformer.load_from_checkpoint(checkpoint_path)
    tft.eval()
    return tft

@st.cache_resource
def load_granite():
    model_path = "ibm-granite/granite-4.1-8b"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True, 
        bnb_4bit_compute_dtype=torch.float16
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        device_map="auto", 
        quantization_config=quantization_config
    )
    model.eval()
    
    return tokenizer, model

tokenizer, model = load_granite()


@st.cache_data
def load_local_data():
    return pd.read_csv("application/data/master_df.csv")

@st.cache_data
def get_all_routes():
    try:
        df = load_local_data()
        routes = df['route_name'].unique()
        return sorted([str(r) for r in routes])
    except Exception as e:
        st.error(f"Could not load routes. Ensure master_df.csv is uploaded to IBM Cloud! Details: {e}")
        return ["30", "33", "39A", "45", "47", "49.1", "49.2", "53", "61", "67", "OC3"]

def fetch_live_data(route, day, time_val):
    if not route:
        return None

    try:
        df = load_local_data()
        
        filtered_df = df[df['route_name'].astype(str) == str(route)].copy()
        
        if 'time_slot' in filtered_df.columns:
            filtered_df['time_slot'] = pd.to_datetime(filtered_df['time_slot'])
            filtered_df = filtered_df.sort_values('time_slot').reset_index(drop=True)
            
        if day and time_val:
            day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
            target_day = day_map.get(day)
            target_hour = time_val.hour
            
            matches = filtered_df[(filtered_df['time_slot'].dt.dayofweek == target_day) & 
                                  (filtered_df['time_slot'].dt.hour == target_hour)]
            
            if not matches.empty:
                cutoff_index = matches.index[-1]
                filtered_df = filtered_df.loc[:cutoff_index].copy()
                filtered_df = filtered_df.reset_index(drop=True)
            else:
                # If the bus doesn't run at this selected time, return empty
                return pd.DataFrame()

        filtered_df['time_idx'] = filtered_df.index
        
        if not filtered_df.empty:
            return filtered_df
        else:
            return pd.DataFrame() 
            
    except Exception as e:
        st.error(f"Data filtering error: {e}")
        return None

# Prediction and Classification Functions
def run_frequency_classification(live_data_df):
    if live_data_df is None or live_data_df.empty:
        return "N/A"
    
    classifier = load_frequency_classifier()
    
    frequency_features = [
        'hour_of_day', 'is_weekend', 
        'mean_hw_lag1', 'std_hw_lag1', 'cv_lag1', 'trip_count_lag1',
        'trip_count_roll3_mean', 'headway_roll3_mean', 'cv_roll3_mean',
        'hist_avg_trips', 'hist_avg_hw'  
    ]
    
    try:
        model_input = live_data_df[frequency_features].tail(1)
        prediction = classifier.predict(model_input)
        
        if prediction[0] == 1:
            return "High Frequency"
        else:
            return "Low Frequency"
            
    except Exception as e:
        print(f"Classification Error: {e}")
        return "Error"
    
def run_tft_prediction(live_data_df):
    if live_data_df is None or live_data_df.empty:
        return "N/A", None # Fixed: Now 2 variables
        
    tft_model = load_tft_model()
    
    try:
        if 'hour' in live_data_df.columns:
            live_data_df['hour_str'] = live_data_df['hour'].astype(str)
        if 'dayofweek' in live_data_df.columns:
            live_data_df['dayofweek_str'] = live_data_df['dayofweek'].astype(str)
        
        categoricals = ['route_name', 'hour_str', 'dayofweek_str']
        for col in categoricals:
            if col in live_data_df.columns:
                live_data_df[col] = live_data_df[col].astype(str)
                
        reals = ['total_tickets', 'total_transfers', 'lat', 'lng', 'total_gps_pings']
        for col in reals:
            if col in live_data_df.columns:
                live_data_df[col] = live_data_df[col].astype(float)
                
        if 'time_idx' in live_data_df.columns:
            live_data_df['time_idx'] = live_data_df['time_idx'].astype(int)

        predictions = tft_model.predict(live_data_df)
        forecast_array = predictions.flatten().cpu().numpy()
        pred_value = int(np.round(forecast_array[-1]))
        
        predicted_demand = f"Est. {pred_value} passengers"
        
        return predicted_demand, forecast_array # 2 variables
        
    except Exception as e:
        st.error(f"Prediction error: Please ensure the dataframe matches the training columns. Details: {e}")
        return "Error", None 

def retrieve_kb_context(query, k=2):
    try:
        # Convert the user's question into a vector
        query_vector = embedder.encode([query]).astype("float32")
        
        # Search FAISS for the closest matches
        distances, indices = kb_index.search(query_vector, k)
        
        retrieved_docs = []
        for idx in indices[0]:
            if idx != -1 and idx < len(kb_meta):
                retrieved_docs.append(kb_meta[idx]["content"])
                
        if retrieved_docs:
            return "\n".join(retrieved_docs)
        return "No relevant policy or route documents found."
    except Exception as e:
        print(f"RAG Retrieval Error: {e}")
        return "Knowledge base search unavailable."
    
# UI
st.title("Transit Demand and Mobility Intelligence Framework")
st.markdown("""
Welcome to the interactive transit forecasting dashboard. 
Ask our AI assistant questions about the Niterói transit network, historical headway patterns, or our predictive performance.
""")
st.divider() 
chat_col, map_col = st.columns([3, 2])

def reset_chat():
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am ready to answer questions."}
    ]

with st.sidebar:
    st.header("Add Context")
    
    dynamic_route_list = get_all_routes()

    selected_route = st.selectbox(
        "Select Route",
        options=dynamic_route_list, 
        index=None,
        placeholder="Choose a route",
        on_change=reset_chat
    )

    selected_day = st.selectbox(
        "Select Day of the Week",
        ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
        index=None,
        placeholder="Choose a day",
        on_change=reset_chat
    )

    # Generate a list of time objects strictly on the hour (0-23)
    hour_options = [datetime.time(hour=h) for h in range(24)]

    selected_time = st.selectbox(
        "Select Target Hour",
        options=hour_options,
        format_func=lambda t: t.strftime('%I:00 %p'), 
        index=None,
        placeholder="Choose an hour",
        on_change=reset_chat
    )

    selected_social_data = st.selectbox(
        "Select Social Data",
        ("Primary Schools", "Pre-schools", "Middle Schools", "Universities", "Hospitals", "Pharmacies", "Bicycle Stations", "Private Parking Lots", "Rotating Parking Spaces", "Restaurants"),
        index=None,
        placeholder="Choose social data",
        on_change=reset_chat
    )

    selected_card_type = st.selectbox(
        "Select Card Type",
        ("No card (Cash)", "Standard fare card", "Student free pass", "Working/Labor pass", "Senior free pass"),
        index=None,
        placeholder="Choose a card type",
        on_change=reset_chat
    )
    
    
with chat_col:
    st.subheader("AI Assistant")

    messages_container = st.container(height=500)

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! I am ready to answer questions."}
        ]

    for message in st.session_state.messages:
        with messages_container.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about the transit data or forecasting results..."):

        with messages_container.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        #Router Application
        query_type = detect_query_type(prompt)
        live_data = fetch_live_data(selected_route, selected_day, selected_time)
        forecast_array = None

        #Base Context Builder
        active_context = []
        if selected_route:
            active_context.append(f"Route: {selected_route}")
        if selected_day:
            active_context.append(f"Day: {selected_day}")
        if selected_time:
            # Shifted to Hourly Aggregate formatting
            active_context.append(f"Target Hour: {selected_time.hour}:00 (Hourly Aggregate)")
            
        if selected_social_data:
            prefix_map = {
                "Universities": "university", "Hospitals": "hospital",
                "Pharmacies": "pharmacy", "Bicycle Stations": "bicycle_station",
                "Private Parking Lots": "private_parking", "Rotating Parking Spaces": "rotating_parking",
                "Restaurants": "restaurant", "Primary Schools": "primary_school",
                "Pre-schools": "preschool", "Middle Schools": "middle_school"
            }
            
            prefix = prefix_map.get(selected_social_data)
            
            if prefix and live_data is not None and not live_data.empty:
                        dist_col = f'distance_to_{prefix}_meters'
                        name_col = f'nearest_{prefix}'
                        
                        if dist_col in live_data.columns and name_col in live_data.columns:
                            valid_live = live_data.dropna(subset=[dist_col])
                            if not valid_live.empty:
                                min_idx = valid_live[dist_col].idxmin()
                                recent_dist = valid_live.loc[min_idx, dist_col]
                                recent_name = valid_live.loc[min_idx, name_col]
                                
                                # Calculate route-wide average to give the model true balance
                                avg_dist = valid_live[dist_col].mean()
                                
                                active_context.append(
                                    f"SPATIAL METRIC RECORD:\n"
                                    f"- Feature Type: {selected_social_data}\n"
                                    f"- Absolute Closest Point: '{recent_name}' ({recent_dist:.1f} meters)\n"
                                    f"- Route-Wide Average Distance: {avg_dist:.1f} meters"
                                )
                            else:
                                active_context.append(f"Selected Social Feature: {selected_social_data} (Proximity data unavailable)")
                        else:
                            active_context.append(f"Selected Social Feature: {selected_social_data} (Columns missing)")
            else:
                active_context.append(f"Selected Social Feature: {selected_social_data}")
        if selected_card_type:
            card_column_map = {
                "No card (Cash)": "cash_tickets",
                "Standard fare card": "standard_tickets",
                "Student free pass": "student_tickets",
                "Working/Labor pass": "labor_tickets",
                "Senior free pass": "senior_tickets"
            }
            
            target_col = card_column_map.get(selected_card_type)
            
            if target_col and live_data is not None and not live_data.empty and target_col in live_data.columns:
                # Calculate the historical percentage of this card type at this hour
                total_historical = live_data['total_tickets'].iloc[-1]
                card_historical = live_data[target_col].iloc[-1]
                
                if total_historical > 0:
                    percentage = (card_historical / total_historical) * 100
                    active_context.append(f"Target Demographic: {selected_card_type} ({percentage:.1f}% of historical riders at this hour).")
                else:
                    active_context.append(f"Target Demographic: {selected_card_type}")
            else:
                active_context.append(f"Target Demographic: {selected_card_type}")

        #Regression Injection
        if query_type in ["regression", "both"]:
            ml_predicted_demand, forecast_array = run_tft_prediction(live_data)
            active_context.append(f"TFT Predicted Demand: {ml_predicted_demand}")

        #Classification Injection
        if query_type in ["classification", "both"]:
            predicted_service_frequency = run_frequency_classification(live_data)
            active_context.append(f"Predicted Service Frequency: {predicted_service_frequency}")
            
            if live_data is not None and not live_data.empty and 'hist_avg_trips' in live_data.columns:
                hist_buses = live_data['hist_avg_trips'].iloc[-1]
                if pd.notna(hist_buses):
                    active_context.append(f"Historical norm for this route/time is {hist_buses} bus departures per hour.")

        # RAG Search: Query the Knowledge Base
        kb_text = retrieve_kb_context(prompt)
        active_context.append(f"Official Municipal Policy & Route Profiles:\n{kb_text}")

        context_str = (
            ", ".join(active_context)
            if active_context
            else "No specific sidebar filters applied."
        )

        #Prompt Engineering
        system_prompt = (
            "You are the operational intelligence engine of the Niterói Mobility Dashboard. You are speaking directly to municipal transit planners and dispatchers.\n\n"
            f"LIVE SYSTEM DATA:\n[{context_str}]\n\n"
            "INSTRUCTIONS:\n"
            "1. ADAPTIVE FORMATTING: Unless the user explicitly requests a summary, skip conversational introductions and dive directly into tactical operational analysis using bullet points.\n"
            "2. CONCISE TACTICS: Keep responses tight and actionable. Default to a maximum of 3-4 concise bullet points. Avoid fluffy concluding paragraphs.\n"
            "3. STRICTLY OPERATIONAL: You are advising a real-time terminal dispatcher. DO NOT recommend 'monitoring,' 'partnerships,' or 'general accessibility'. Focus on immediate tactical interventions: e.g., holding buses, injecting reserve fleet, short-turning, or adjusting dwell times.\n"
            "4. SYNTHESIZE: Cross-reference the ML predictions (demand/headway) with the Official Municipal Policy and Route Profiles. Explain the 'why' behind the numbers.\n"
            "5. NATURAL AUTHORITY: Speak confidently as the intelligence system. However, when you lack information about a route, say 'This isn't in our data.'Never use phrases like 'Based on the provided context', 'The document says', or 'According to the data'. Treat the injected data as your own inherent expertise.\n"
            "6. METRIC SEPARATION: Discuss demand and frequency predictions as distinct metrics. Do not imply passenger demand causes service frequency unless the policy explicitly links them.\n"
            "7. OUT OF BOUNDS: If the user asks for information completely outside transit or spatial mobility, state 'I don't have that information available.'\n"
            "8. ANTI-HALLUCINATION: If asked to explain a specific anomaly and the data lacks the context, state: 'Insufficient data to determine root cause.' Do NOT use this phrase as a default response if you can otherwise answer the prompt. Never invent geographical features.\n" 
            "9. DEMOGRAPHIC ISOLATION: The TFT predicted demand represents the TOTAL passenger count. If a Target Demographic (Card Type) and its historical percentage are provided, calculate the estimated volume for that specific group based on the total forecast. Discuss how that specific demographic impacts boarding times, dwell times, or fare collection. Do NOT assume all forecasted passengers belong to this demographic.\n"
            "10. SOCIAL EXPLICITNESS: If a social feature is selected, you must include it in your tactical analysis of demand and frequency predictions. If no social feature is selected, you may omit it from your analysis.\n"
            "11. BALANCED SPATIAL ANALYSIS: Compare the absolute minimum distance against the route-wide average distance. If a route has a close minimum point but a high average distance, explain that accessibility is localized to that specific segment rather than describing the entire route as universally accessible.\n"
            "12. SINGLE-ROUTE ISOLATION: Focus exclusively on the target route provided in the current telemetry block. Never compare against, mention, or reference routes from previous turns in the chat history."
        )

        formatted_messages = [{"role": "system", "content": system_prompt}]
        for msg in st.session_state.messages:
            formatted_messages.append(
                {"role": msg["role"], "content": msg["content"]}
            )

        with messages_container.chat_message("assistant"):
            with st.spinner("Analyzing transit context..."):
                
                chat_text = tokenizer.apply_chat_template(
                    formatted_messages, 
                    tokenize=False, 
                    add_generation_prompt=True
                )
                
                input_tokens = tokenizer(chat_text, return_tensors="pt").to(model.device)
                
                with torch.no_grad(): 
                    output = model.generate(
                        **input_tokens, 
                        max_new_tokens=768,
                        temperature=0.1,
                        top_p=0.9,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id 
                    )
                
                new_tokens = output[0][input_tokens["input_ids"].shape[-1]:]
                response_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
                
                st.markdown(response_text)

        st.session_state.messages.append(
            {"role": "assistant", "content": response_text}
        )

with map_col:

    st.subheader("Route Map")
    
    if prompt and live_data is not None and not live_data.empty:
        route_path = live_data[['lat', 'lng']].copy()
        
        route_path['lat'] = route_path['lat'].round(4)
        route_path['lng'] = route_path['lng'].round(4)
        
        static_route_shape = route_path.drop_duplicates()
        static_route_shape = static_route_shape.rename(columns={'lat': 'latitude', 'lng': 'longitude'})
        
        st.map(static_route_shape, size=15, color="#FF4B4B")
        
    else:
        test_data = pd.DataFrame({
            "latitude": [-22.8772],
            "longitude": [-43.1140]
        })
        st.map(test_data)
    
    st.subheader("Demand Forecast (Next 6 Hours)")
    
    if prompt and live_data is not None and not live_data.empty and forecast_array is not None:
        history = live_data[['time_slot', 'total_tickets']].tail(12).copy()
        history = history.rename(columns={'total_tickets': 'Actual Passengers'})
        history['time_slot'] = pd.to_datetime(history['time_slot'])
        history.set_index('time_slot', inplace=True)
        
        last_time = history.index[-1]
        last_value = history['Actual Passengers'].iloc[-1]
        
        future_times = [last_time + pd.Timedelta(hours=i) for i in range(1, len(forecast_array) + 1)]
        
        forecast_df = pd.DataFrame({
            'Forecasted Passengers': forecast_array
        }, index=future_times)
        
        forecast_df.loc[last_time, 'Forecasted Passengers'] = last_value
        forecast_df = forecast_df.sort_index() 
        
        chart_data = pd.concat([history, forecast_df])
        st.line_chart(chart_data)
    else:
        st.info("Submit a demand-related prompt to generate the forecast graph.")