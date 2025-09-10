# 🔬 Research Assistant Streamlit App

This is a powerful research assistant application built with Streamlit, Google Gemini, and LangChain. It provides a secure, multi-user environment for conducting research, with features like deep web search, document analysis, and persistent chat histories.

## ✨ Features

-   **User Login**: Simple login to keep user data separate.
-   **User-Specific Chat History**: Chats are saved per user and can be re-opened from the sidebar.
-   **Deep Search**: Utilizes Tavily's search API via a LangChain agent to find authentic, relevant sources from the internet.
-   **Source Citation**: The AI agent is prompted to cite the sources it used at the end of every response.
-   **Document Upload**: Users can upload PDF documents to ground the conversation and ask questions specific to the document's content.
-   **Context-Aware Chat**: The assistant remembers previous messages within a single chat session, including the context from any uploaded documents.
-   **ReAct Prompting**: Leverages a LangChain ReAct agent, which allows the model to "Reason" (think about the steps) and "Act" (use tools like web search) to formulate its answer.
-   **Grounded & Factual**: By using a search-augmented generation approach, the model is guided to answer from the information it finds, significantly reducing hallucinations.

## 🛠️ Setup & Installation

Follow these steps to get the application running locally.

### 1. Prerequisites

-   Python 3.8+
-   A Google Gemini API Key. You can get one from [Google AI Studio](https://makersuite.google.com/app/apikey).
-   A Tavily API Key. You can get one from the [Tavily AI website](https://tavily.com/).

### 2. Clone the Repository

```bash
git clone <your-repo-url>
cd <your-repo-folder>