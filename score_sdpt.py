import os
import re
import pandas as pd
import spacy

# Load the English NLP model
nlp = spacy.load("en_core_web_sm")

# --- CONFIGURATION ---
INPUT_FOLDER = "input_transcripts"
OUTPUT_FOLDER = "output_scores"

# Mapping Investigator Priming phrases to Item Numbers
# We look for these key phrases in the *INV lines to know which item we are on.
ITEM_MAP = {
    # Block 1
    "going up": "1.1",
    "getting wet": "1.2",
    "coming down": "1.3",
    "falling down": "1.4",
    "rolling in": "1.5",
    "spilling out": "1.6",
    "closing": "1.7",
    "stopping": "1.8",
    "moving": "1.9",
    "breaking": "1.10", # Transcript might say 'ice is breaking'
    "cooking": "1.11",
    "turning": "1.12",
    # Block 2
    "drinking": "2.1",
    "washing": "2.2", # grandma washing
    "riding": "2.3",  # riding motorcycle -> riding horse
    "driving": "2.4", # turkey driving
    "drawing": "2.5", # drawing a boat
    "throwing": "2.6", # throwing footballs
    "holding": "2.7", # holding dishes
    "climbing": "2.8", # monkey climbing
    "building": "2.9", # building snowman
    "feeding": "2.10", # feeding baby
    "pulling": "2.11", # horse pulling
    "chasing": "2.12"  # cat chasing
}

def clean_utterance(text):
    """Cleans CHA formatting codes like [+ sr], xxx, 0np."""
    text = re.sub(r'\[.*?\]', '', text)  # Remove brackets contents
    text = re.sub(r'\bxxx\b', '', text, flags=re.IGNORECASE) # Remove xxx
    text = re.sub(r'0\w+', '', text) # Remove codes starting with 0
    text = re.sub(r'[<>]', '', text) # Remove <>
    text = re.sub(r'\(\.\)', '', text) # Remove (.)
    text = re.sub(r'[^a-zA-Z\s\']', '', text) # Remove punctuation except apostrophes
    return text.strip()

def analyze_sentence(text):
    """
    Analyzes text to find Subject, Lexical Verb, and Classify as AL/CL/No.
    Returns: (Subject, Verb, Classification)
    """
    if not text:
        return "N/A", "N/A", "No"

    doc = nlp(text)
    
    subj = None
    lexical_verb = None
    has_aux = False
    
    # NLP Parse
    for token in doc:
        # Check for Subject
        if token.dep_ in ["nsubj", "nsubjpass", "propn", "pron"]:
            subj = token.text
        
        # Check for Lexical Verb (Exclude 'be' verbs if they are ROOT)
        if token.pos_ == "VERB":
            if token.lemma_ == "be":
                # If it's a copula ("It is wet"), it's likely not a lexical verb in this context
                pass
            else:
                lexical_verb = token.text
                
                # Check children for auxiliaries (is, are, 's)
                children = [child for child in token.children]
                for child in children:
                    if child.dep_ == "aux" or child.lemma_ == "be":
                        has_aux = True

    # --- SCORING LOGIC ---
    
    # Logic 1: Must have Subject AND Lexical Verb to be a Sentence
    if subj and lexical_verb:
        # Logic 2: Check AL (Adult-like) vs CL (Child-like)
        if has_aux:
            classification = "Yes AL"
        else:
            classification = "Yes CL"
    else:
        classification = "No"

    # Formatting for empty results
    subj = subj if subj else "N/A"
    lexical_verb = lexical_verb if lexical_verb else "N/A"
    
    return subj, lexical_verb, classification

def process_transcript(file_path):
    print(f"Processing {file_path}...")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    scores = {}
    current_item = None
    looking_for_response = False

    # Initialize all items to empty
    for item in ITEM_MAP.values():
        scores[item] = {"Response": "", "Subject": "", "Verb": "", "Score": ""}

    for i, line in enumerate(lines):
        line = line.strip()
        
        # 1. Detect Investigator Priming Line (*INV)
        if line.startswith("*INV"):
            # Check if this line contains a keyword from our map
            for key, item_id in ITEM_MAP.items():
                if key in line:
                    current_item = item_id
                    looking_for_response = False # Reset, wait for "what's happening"
                    break
            
            # 2. Detect the trigger question "what's happening"
            if "happening" in line and current_item:
                looking_for_response = True
                continue

        # 3. Detect Child's Response (*CHI) ONLY after the trigger
        if line.startswith("*CHI") and current_item and looking_for_response:
            raw_text = line.split(":", 1)[1]
            clean_text = clean_utterance(raw_text)
            
            # Analyze
            subj, verb, classification = analyze_sentence(clean_text)
            
            # Store data
            scores[current_item] = {
                "Response": clean_text,
                "Subject": subj,
                "Verb": verb,
                "Score": classification
            }
            
            # Reset flags to avoid overwriting with later chatter
            looking_for_response = False 

    return scores

def generate_excel(scores, filename):
    data = []
    
    # Define Blocks
    block1_items = [f"1.{i}" for i in range(1, 13)]
    block2_items = [f"2.{i}" for i in range(1, 13)]
    
    # Helper to process blocks
    def process_block(items):
        block_data = []
        subjects = set()
        verbs = set()
        total_sentences = 0
        
        for item in items:
            entry = scores.get(item, {"Response": "Not Found", "Subject": "", "Verb": "", "Score": ""})
            
            # Tracking for totals
            if "Yes" in entry["Score"]:
                total_sentences += 1
                if entry["Subject"] != "N/A": subjects.add(entry["Subject"].lower())
                if entry["Verb"] != "N/A": verbs.add(entry["Verb"].lower())
                
            block_data.append({
                "Item": item,
                "Child Response": entry["Response"],
                "Subject": entry["Subject"],
                "Lexical Verb": entry["Verb"],
                "Sentence?": entry["Score"]
            })
        return block_data, len(subjects), len(verbs), total_sentences

    # Process Block 1
    b1_data, b1_sub, b1_vb, b1_tot = process_block(block1_items)
    data.extend(b1_data)
    data.append({"Item": "BLOCK 1 TOTALS", "Child Response": "", "Subject": b1_sub, "Lexical Verb": b1_vb, "Sentence?": b1_tot})
    
    # Process Block 2
    b2_data, b2_sub, b2_vb, b2_tot = process_block(block2_items)
    data.extend(b2_data)
    data.append({"Item": "BLOCK 2 TOTALS", "Child Response": "", "Subject": b2_sub, "Lexical Verb": b2_vb, "Sentence?": b2_tot})
    
    # Grand Totals
    # Note: We need sets of unique subjects/verbs across BOTH blocks
    all_subjects = set()
    all_verbs = set()
    total_score = 0
    
    for item_key in scores:
        entry = scores[item_key]
        if "Yes" in entry["Score"]:
            total_score += 1
            if entry["Subject"] != "N/A": all_subjects.add(entry["Subject"].lower())
            if entry["Verb"] != "N/A": all_verbs.add(entry["Verb"].lower())

    data.append({"Item": "---", "Child Response": "---", "Subject": "---", "Lexical Verb": "---", "Sentence?": "---"})
    data.append({
        "Item": "GRAND TOTAL", 
        "Child Response": "", 
        "Subject": len(all_subjects), 
        "Lexical Verb": len(all_verbs), 
        "Sentence?": total_score
    })

    # Create DataFrame
    df = pd.DataFrame(data)
    output_path = os.path.join(OUTPUT_FOLDER, f"{filename}.xlsx")
    df.to_excel(output_path, index=False)
    print(f"Created: {output_path}")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Create folders if they don't exist
    if not os.path.exists(INPUT_FOLDER):
        os.makedirs(INPUT_FOLDER)
        print(f"Created folder '{INPUT_FOLDER}'. Please put transcript files here.")
    
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    # Process all files in input folder
    files = [f for f in os.listdir(INPUT_FOLDER) if f.endswith('.cha') or f.endswith('.txt')]
    
    if not files:
        print(f"No files found in '{INPUT_FOLDER}'.")
    else:
        for filename in files:
            file_path = os.path.join(INPUT_FOLDER, filename)
            scores = process_transcript(file_path)
            generate_excel(scores, filename.split('.')[0])
        print("\nAll done! Check the 'output_scores' folder.")