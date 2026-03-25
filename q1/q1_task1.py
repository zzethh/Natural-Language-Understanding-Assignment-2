import os
import requests
from bs4 import BeautifulSoup
import re
import string
from wordcloud import WordCloud
import matplotlib.pyplot as plt

def scrape_iitj_text(url):
    """
    Hitting the IITJ website to grab text. 
    Treating each URL as a single 'document' for our stats later.
    """
    try:
        # pretending to be a normal browser so we don't get blocked by the server
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status() # will throw an error if the page is down or broken
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # dropping script and style elements because we only want english text, no javascript code
        for script in soup(["script", "style"]):
            script.extract()
            
        # getting all the text and stripping leading/trailing whitespace
        text = soup.get_text(separator=' ')
        
        return text
    
    except Exception as e:
        print(f"Oops, failed to scrape {url}. Error: {e}")
        return ""

def clean_and_tokenize(raw_text):
    """
    Cleaning the messy scraped text to get a neat list of tokens.
    """
    # replacing multiple spaces/newlines with a single space to clean things up
    text = re.sub(r'\s+', ' ', raw_text)
    
    # lowercasing everything so 'IITJ' and 'iitj' are counted as the exact same token
    text = text.lower()
    
    # stripping punctuation - using maketrans since it's super fast and efficient
    translator = str.maketrans('', '', string.punctuation)
    text_no_punct = text.translate(translator)
    
    # removing numbers (dates, course codes, etc.) as they aren't super useful for word embeddings here
    text_clean = re.sub(r'\d+', '', text_no_punct)
    
    # tokenizing by simply splitting on spaces
    tokens = text_clean.split()
    
    return tokens

def main_task1():
    # As per instructions, we need at least 3 sources and MUST include academic regulations.
    urls_to_scrape = [
        "https://iitj.ac.in/office-of-academics/en/academic-regulations", 
        "https://iitj.ac.in/office-of-academics/en/circulars",
        "https://www.iitj.ac.in/computer-science-engineering/en/projects",
        "https://www.iitj.ac.in/"
    ]
    
    all_tokens = []
    all_raw_text = []
    total_documents = 0
    
    print("Starting the scraping process...")
    
    for url in urls_to_scrape:
        print(f"Scraping: {url}")
        raw_text = scrape_iitj_text(url)
        
        if raw_text:
            total_documents += 1
            all_raw_text.append(raw_text)
            tokens = clean_and_tokenize(raw_text)
            all_tokens.extend(tokens)
            
    # Reporting the required Dataset Statistics
    vocab = set(all_tokens)
    print("Dataset statistics:")
    print(f"Total number of documents: {total_documents}")
    print(f"Total number of tokens: {len(all_tokens)}")
    print(f"Vocabulary size: {len(vocab)}")
    
    # Figure out where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Saving the raw scraped text before any preprocessing
    raw_path = os.path.join(script_dir, "raw_iitj_corpus.txt")
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(all_raw_text))
    print(f"Saved raw corpus to: {raw_path}")
    
    # Saving the cleaned corpus to a file for later deliverables
    corpus_path = os.path.join(script_dir, "cleaned_iitj_corpus.txt")
    with open(corpus_path, "w", encoding="utf-8") as f:
        f.write(" ".join(all_tokens))
    print(f"Saved cleaned corpus to: {corpus_path}")
    
    # Generating the Word Cloud
    if all_tokens:
        print("Generating word cloud...")
        text_for_cloud = " ".join(all_tokens)
        
        wordcloud = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(text_for_cloud)
        
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis("off")
        plt.title("Word Cloud of IIT Jodhpur Corpus")
        
        # Saving the plot into the outputs folder
        image_path = os.path.join(script_dir, "outputs", "iitj_wordcloud.png")
        plt.savefig(image_path, bbox_inches='tight')
        print(f"Saved word cloud image as: {image_path}")
        
if __name__ == "__main__":
    main_task1()