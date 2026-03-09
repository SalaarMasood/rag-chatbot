import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain.document_loaders import TextLoader
import os
from uuid import uuid4
from langchain_huggingface import HuggingFaceEndpoint
from langchain_pinecone import PineconeVectorStore
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain.embeddings import HuggingFaceEmbeddings
from pinecone import Pinecone, ServerlessSpec
from langchain.document_loaders import PyMuPDFLoader
from langchain.document_loaders import WikipediaLoader
from langchain.schema import Document
from typing import List
from langchain.text_splitter import CharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))



class ResearchChatbot:
    # TODO: To be implemented
    def __init__(self):
        self.loader = None  
        self.vector_store = None  
        self.history = {} 
        self.cache = {}  
        
        self.wiki_loader = WikipediaLoader(query="")
        
        
        self.repo_id = "mistralai/Mixtral-8x7B-Instruct-v0.1"
        self.llm = HuggingFaceEndpoint(
            repo_id=self.repo_id,
            temperature=0.8,
            top_k=50,
            huggingfacehub_api_token=os.getenv('HUGGINGFACE_API_KEY')
        )
        
        paperPromptTemplate = """
        You are a knowledgeable research assistant. Provide clear and accurate answers based on the following excerpts from a research paper. Your response should be concise and directly address the user's question.
        If the provided excerpts do not contain enough information to answer the question, respond with 'I don't know.' However, try to provide as much relevant information as possible based on the available context. Do not speculate or fabricate information beyond what is present in the provided context.

        Context: {context}
        Question: {question}
        Answer:
        """

        

        self.paperPrompt = PromptTemplate(template=paperPromptTemplate, input_variables=["context", "question"])
        
        #-----------------------------------------------------------------------------#
        
        wikiPromptTemplate = """
        You are an intelligent assistant tasked with providing clear, concise, and accurate answers based strictly on the given Wikipedia content. 
        Do not include any information that is not found within the provided context. If the context does not provide sufficient information to answer the question, simply state 'I don't know.' 

        Guidelines:
        - Prioritize brevity and clarity. Avoid unnecessary repetition.
        - If the user's question can be answered in multiple ways, provide only the most relevant or commonly accepted answer.
        - Do not speculate or generate any information that is not found in the context.

        Context: {context}

        Question: {question}

        Answer:
        """

        self.wikiPrompt = PromptTemplate(template=wikiPromptTemplate, input_variables=["context", "question"])
        
        #-----------------------------------------------------------------------------#
        
        generalPromptTemplate="""
        You are a helpful assistant. Give a concise and informative answer to the user's question.
        
        Question: {question}
        Answer:
        """
        
        self.generalPrompt = PromptTemplate(template=generalPromptTemplate, input_variables=["question"])
        
        self.generalChain = (
            self.generalPrompt
            | self.llm
            | StrOutputParser()
        )
        
        #-----------------------------------------------------------------------------#
        
        classifierPromptTemplate = """
        You are a classification expert. Classify the following user question with one word: "WIKIPEDIA", "PAPER", or "GENERAL".

        Classification Criteria:
        - "WIKIPEDIA": The question mentions Wikipedia explicitly or references an article title enclosed in backticks (`).
        - "PAPER": The question is related to academic research or any of the following research papers:
            - 'Can Foundation Models Perform Zero-Shot Task Specification For Robot Manipulation'
            - 'Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing'
            - 'Improving Vision-Inspired Keyword Spotting Using Dynamic Module Skipping in Streaming Conformer Encoder'
            - 'Large Language Models Understand and Can Be Enhanced by Emotional Stimuli'
            The question mentions terms like "abstract," "conclusion," "summary," "evaluation," or "methodology."
        - "GENERAL": The question does not fit the other two categories, such as questions on general knowledge or open-ended inquiries.

        **ONLY** respond with one of the words: "WIKIPEDIA", "PAPER", or "GENERAL". Do NOT provide any additional text.

        Question: {question}
        Classification:
        """
        
        self.classifierPrompt = PromptTemplate(template=classifierPromptTemplate, input_variables=["question"])
        
        self.classifierChain = (
            self.classifierPrompt
            | self.llm
            | StrOutputParser()
        )
        
    
    def fetch_wikipedia_content(self, query: str) -> str:
        try:
            start = query.find('`') + 1
            end = query.rfind('`')
            if start == 0 or end == -1 or start >= end:
                raise ValueError("Invalid Wikipedia query format. Please provide a title enclosed in backticks (`).")
            
            title = query[start:end]            
            self.wiki_loader.query = title
            
            docs: List[Document] = self.wiki_loader.load()

            if not docs:
                raise ValueError(f"No content found for the Wikipedia title '{title}'.")
            
            content = docs[0].page_content
            return content

        except Exception as e:
            print(f"An error occurred: {str(e)}")
            return f"Error: {str(e)}"


    
    def generate_from_wikipedia(self, query: str):
        wiki_content = self.fetch_wikipedia_content(query)
        
        # wikiChain = (
        #     {"context": wiki_content, "question": query} 
        #     | wikiPromptTemplate 
        #     | self.llm
        #     | StrOutputParser() 
        # )

        # response = wikiChain.invoke(query)
        
        wiki_chain_input = self.wikiPrompt.format(context=wiki_content, question=query)

        response = self.llm.invoke(wiki_chain_input)

        return response
    
    def remove_stop_words(self, query: str) -> str:
        words = re.findall(r'\w+', query)
        
        filtered_words = []
        for word in words:
            if word.lower() not in stop_words:
                filtered_words.append(word)
                
        return ' '.join(filtered_words)

    
    
    def fetch_paper_content(self, query: str) -> str:
        modified_query = self.remove_stop_words(query)
        
        # print("the query is: ", query)
        # print("the modified query is: ", modified_query)
        
        relevant_docs = self.vector_store.similarity_search(
            modified_query,
            k=5
        )
        # print("\n--- Retrieved Document Chunks ---")
        # for i, doc in enumerate(relevant_docs):
        #     print(f"Chunk {i}:\n{doc.page_content[:500]}\nMetadata: {doc.metadata}")
        #     print("--------")

        if relevant_docs:
            content = "\n\n".join([doc.page_content for doc in relevant_docs])
        else:
            content = "I could not retrieve relevant information from the research papers."

        return content

    def generate_from_papers(self, query: str):
        paper_content = self.fetch_paper_content(query)
        
        if "I could not retrieve" in paper_content:
            return paper_content

        # paper_chain_input = {
        #     "context": paper_content,
        #     "question": query
        # }
        
        paper_chain_input = self.paperPrompt.format(context=paper_content, question=query)
        
        # print("\n--- Final Prompt for LLM ---")
        # print(paper_chain_input)
        # print("--------")

        response = self.llm.invoke(paper_chain_input)
        
        return response
      

    # TODO: To be implemented
    def load_papers(self):
        papers_dir = r"D:\LUMS\5TH SEMESTER\LLM (CS6303)\Assignments\Assignment 1\CS6303_PA1\papers"
        
        all_documents = []

        for file_name in os.listdir(papers_dir):
            if file_name.endswith('.pdf'):
                pdf_path = os.path.join(papers_dir, file_name)
                loader = PyPDFLoader(pdf_path)
                document = loader.load()
                all_documents.extend(document)

        text_splitter = CharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=100
        )
        # text_splitter = RecursiveCharacterTextSplitter(
        #     chunk_size=2000,  # Reasonable chunk size
        #     chunk_overlap=100,  # Small overlap to maintain context across chunks
        #     separators=["\n\n", "\n", " ", ""]  # Helps avoid breaking mid-sentence or mid-paragraph
        # )
        
        split_docs = text_splitter.split_documents(all_documents)

        # for i, doc in enumerate(split_docs[:5]):
        #     print(f"Chunk {i}:\n{doc.page_content[:1500]}")
        #     print("--------")

        self.loader = split_docs
    
            
    # TODO: To be implemented
    def store_papers(self):
        pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
        
        index_name = "research-chatbot"
        if index_name not in pc.list_indexes().names():
            pc.create_index(
            name=index_name,
            dimension=768,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        
        embeddings = HuggingFaceEmbeddings()

        # for i, doc in enumerate(self.loader[:5]):
        #     embedding = embeddings.embed_documents([doc.page_content])  
        #     print(f"Chunk {i} Embedding: {embedding[0][:10]}...")  

        index = pc.Index(index_name)

        self.vector_store = PineconeVectorStore(index=index, embedding=embeddings)

        # uuids = [str(uuid4()) for _ in range(len(self.loader))]
        # self.vector_store.add_documents(documents=self.loader, ids=uuids)
        
        index_stats = index.describe_index_stats()
        
        # condition to check if index is empty
        if 'total_vector_count' in index_stats:
            num_vectors = index_stats['total_vector_count']
        else:
            num_vectors = 0
        
        
        if num_vectors == 0:
            uuids = [str(uuid4()) for _ in range(len(self.loader))]
            self.vector_store.add_documents(documents=self.loader, ids=uuids)
            print(f"Added {len(self.loader)} documents to the vector store.")
        else:
            print("Vector store is not empty. Skipping document addition.")
        

    # TODO: To be implemented
    def generate(self, query):
        query_lower = query.lower().strip()
        if query_lower in self.cache:
            print("Getting response from cache")
            cached_response = self.cache[query_lower]
            self.history = {"query": query, "response": cached_response}
            return cached_response
        
        if self.history:
            previous_response = self.history.get("response")
            query = f"Based on the previous response: '{previous_response}', {query}"
        
        classification = self.classifierChain.invoke({"question": query})
        classification = classification.strip().upper()

        # print(f"Query Classification: {classification}") #############################

        if "PAPER" in classification:
            # print("we in paper")
            response = self.generate_from_papers(query)
                        
        elif "WIKIPEDIA" in classification:
            # print("we in wikipedia")
            response = self.generate_from_wikipedia(query)
            
        else:
            # print("we in general")
            modified_query = self.remove_stop_words(query)
            response = self.generalChain.invoke({"question": modified_query})

        self.cache[query_lower] = response
             
        # print("THE CLASSIFICATION WORD IS: ", classification_type)
        self.history = {"query": query, "response": response}
        
        return response



bot = ResearchChatbot()
bot.load_papers()
bot.store_papers()

st.set_page_config(page_title="Research Assistant Chatbot")
with st.sidebar:
    st.title('Research Assistant Chatbot')

# Function for generating LLM response
def generate_response(input):
    result = bot.generate(input)
    return result

# Store LLM generated responses
if "messages" not in st.session_state.keys():
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I am a research assistant chatbot. How can I help you today?"}]

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User-provided prompt
if input := st.chat_input():
    st.session_state.messages.append({"role": "user", "content": input})
    with st.chat_message("user"):
        st.write(input)

# Generate a new response if last message is not from assistant
if st.session_state.messages[-1]["role"] != "assistant":
    with st.chat_message("assistant"):
        with st.spinner("Working on it.."):
            response = generate_response(input) 
            st.write(response) 
    message = {"role": "assistant", "content": response}
    st.session_state.messages.append(message)