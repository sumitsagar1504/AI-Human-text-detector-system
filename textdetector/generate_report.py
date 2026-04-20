from fpdf import FPDF
import datetime

class ReportPDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'TextDetector Project Report', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def create_report():
    pdf = ReportPDF()
    pdf.add_page()
    pdf.set_font('Arial', '', 12)

    # Project Overview
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, '1. Project Overview', 0, 1)
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 8, "This project aims to distinguish between human-written and AI-generated text using linguistic and statistical features. We've built a complete pipeline from data collection to model evaluation.")
    pdf.ln(5)

    # Phase 1: Dataset Setup
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, '2. Phase 1: Dataset Setup', 0, 1)
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 8, "- HC3 Dataset: Downloaded 24,322 rows of human and ChatGPT answers from HuggingFace.\n- DAIGT V2 Dataset: Downloaded 44,868 rows of text from Kaggle.\n- Kaggle API: Configured credentials for secure data access.")
    pdf.ln(5)

    # Phase 2: Exploration & Preprocessing
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, '3. Phase 2: Preprocessing', 0, 1)
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 8, "- Merged and standardized data into a text + label format.\n- Cleaned text by removing URLs, extra whitespace, and non-ASCII characters.\n- Removed duplicates and very short texts.\n- Result: A high-quality cleaned dataset with 90,605 total rows (49,807 Human, 40,798 AI).")
    pdf.ln(5)

    # Phase 3: Feature Engineering
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, '4. Phase 3: Feature Engineering', 0, 1)
    pdf.set_font('Arial', '', 12)
    pdf.multi_cell(0, 8, "- Extracted 13 linguistic and statistical features from a 20,000-row sample.\n- Features include: Readability (Flesch/Gunning Fog), Entropy (Word/Char), Vocabulary Richness (Unique word ratio), and Structure (Sentence/Word counts).")
    pdf.ln(5)

    # Phase 4: Model Performance
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, '5. Phase 4: Model Training & Evaluation', 0, 1)
    pdf.ln(2)
    
    # Table header
    pdf.set_font('Arial', 'B', 11)
    pdf.cell(45, 10, 'Model', 1)
    pdf.cell(35, 10, 'Accuracy', 1)
    pdf.cell(35, 10, 'Precision', 1)
    pdf.cell(35, 10, 'Recall', 1)
    pdf.cell(35, 10, 'F1 Score', 1)
    pdf.ln()

    # Table data
    pdf.set_font('Arial', '', 11)
    results = [
        ["SVM (RBF Kernel)", "0.9155", "0.9089", "0.9029", "0.9059"],
        ["LightGBM", "0.9148", "0.9056", "0.9051", "0.9054"],
        ["Random Forest", "0.9123", "0.9125", "0.8907", "0.9014"],
        ["Logistic Regression", "0.8288", "0.8118", "0.8069", "0.8094"]
    ]
    for row in results:
        pdf.cell(45, 10, row[0], 1)
        pdf.cell(35, 10, row[1], 1)
        pdf.cell(35, 10, row[2], 1)
        pdf.cell(35, 10, row[3], 1)
        pdf.cell(35, 10, row[4], 1)
        pdf.ln()

    pdf.ln(5)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Best Model: SVM (RBF Kernel)', 0, 1)
    pdf.set_font('Arial', '', 11)
    pdf.multi_cell(0, 8, "- Accuracy: 91.55%\n- F1 Score: 90.59%\n- Most Important Features: num_words, num_chars, and unique_word_ratio.")

    pdf.ln(10)
    pdf.set_font('Arial', 'I', 10)
    pdf.cell(0, 10, f'Report generated on: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', 0, 1, 'R')

    pdf.output('TextDetector_Project_Report.pdf')
    print("PDF report successfully generated: TextDetector_Project_Report.pdf")

if __name__ == "__main__":
    create_report()
