import pdfplumber
from deep_translator import GoogleTranslator
import json
import time

translator = GoogleTranslator(source='pt', target='en')
pdf_path = r"knowledge\PMUS NITEROI.pdf" 
kb_documents = []

with pdfplumber.open(pdf_path) as pdf:
    total_pages = len(pdf.pages)
    print(f"Starting extraction for {total_pages} pages...")
    
    for page_num in range(total_pages): 
        page = pdf.pages[page_num]
        pt_text = page.extract_text()
        
        if pt_text:
            pt_text_clean = " ".join(pt_text.split())
            
            # RETRY LOOP (API Safeguard)
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    en_text = translator.translate(pt_text_clean)
                    
                    doc = {
                        "document_id": f"pmus_page_{page_num + 1}",
                        "doc_type": "official_policy",
                        "source": "PMUS Niteroi 2020-2030",
                        "content": en_text
                    }
                    
                    kb_documents.append(doc)
                    print(f"Successfully processed page {page_num + 1}/{total_pages}")
                    
                    # Increased to 2 seconds for safer pacing
                    time.sleep(2) 
                    
                    # Break out of the retry loop if successful!
                    break 
                    
                except Exception as e:
                    print(f"Attempt {attempt + 1} failed on page {page_num + 1}: {e}")
                    if attempt < max_retries - 1:
                        print("Google API timeout. Waiting 5 seconds before retrying...")
                        time.sleep(5)
                    else:
                        print(f"Moving on. Could not translate page {page_num + 1} after 3 attempts.")
        else:
            print(f"Skipped page {page_num + 1} (No text found)")

with open("niteroi_knowledge_base_FULL.json", "w", encoding="utf-8") as f:
    json.dump(kb_documents, f, indent=4, ensure_ascii=False)

print("Full Knowledge Base JSON created successfully!")