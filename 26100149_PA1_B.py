# %% [markdown]
# # Part B: Building a RAG-Based Researcher Chatbot with LangChain <span style="color:orange">**[75 marks]**</span>
# 
# Now that you have worked with some of the fundamental components of langchain, you will be tasked with building a somewhat more complex chatbot. This chatbot will be your own personal research assistant. It will have access to a collection of research papers and the ability to answer specific questions according to the contents of those papers. Furthermore, the chatbot will also be able to retrieve information from Wikipedia to formulate a response if the user requests so. To standardise marking, a folder named `papers` containing the research papers you should run your chatbot on has been provided to you.
# 
# ---

# %% [markdown]
# ## 0. Instructions
# 
# - Run the entire notebook to ensure everything is working correctly.
# - Modify the chatbot's prompt template(s) to suit your specific use cases (e.g., a different context or more detailed instructions).
# - Do not use GPT or other AI tools to generate code. Refer to documentations instead. It is important you learn these tools yourself for your course projects.

# %% [markdown]
# ## 1. Importing libraries
# 
# Import all of the required libraries here.

# %%
import os
import langchain 
import langchain_community
import langchain_huggingface
import langchain_pinecone 
import pinecone
import dotenv
import streamlit as st

# %% [markdown]
# ### Setting Up API Keys
# 
# Run the following cell to save any additional API keys into the `.env` file. You may edit this file manually instead if you prefer.

# %%
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "YOUR_HUGGINGFACE_API_KEY") 
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "YOUR_PINECONE_API_KEY")       

env_content = f"""
HUGGINGFACE_API_KEY={HUGGINGFACE_API_KEY}
PINECONE_API_KEY={PINECONE_API_KEY}
"""

with open(".env", "w") as file:
    file.write(env_content)

print("Environment variables are saved to .env file.")


# %% [markdown]
# ### Loading the Environment File
# 
# Run the following snippet of code to load the environment file each time you use this notebook

# %%
dotenv.load_dotenv()

# %% [markdown]
# ## 2. ResearchChatbot Class
# 
# This is the class where you will be implementing the chatbot. It contains the following methods:
# 
# - `__init__(self)`: Here you will initialize the chatbot and declare all the required variables/objects, such as the loader, retrievers, llm, prompt templates, etc. <span style="color:red">**[5 marks]**</span>
# 
# - `load_papers(self)`: Here you will load all the research paper documents. <span style="color:red">**[5 marks]**</span>
# 
# - `store_papers(self)`: Here you will connect to the vector database, initialize the vector store and store all the embeddings along with their metadata into the database. <span style="color:red">**[5 marks]**</span>
# 
# - `generate(self, query)`: The user will call this function to generate a response to their query. Here you will invoke the necessary chains and dynamically route the logic further based on the user input. You may assume that the user will make it explicitly clear in their question if they want the chatbot to retrieve a certain Wikipedia article to answer their question. The chatbot should be able to answer questions from the research papers otherwise and must also be capable of responding to general queries. <span style="color:red">**[10 + 10 + 10 marks]**</span>
# 
# __Some things to note:__
# 1. You may assume that the user will use the chatbot properly. `load_papers` and `store_papers` will always be called at least once before `generate`.
# 
# 2. The chatbot should maintain memory/history of the previous user prompts and responses, thus allowing for follow-up questions to be asked. <span style="color:red">**[10 marks]**</span>
# 
# 3. The chatbot should also be capable of caching previous prompts and responses. If the chatbot recieves a prompt it has seen before or something close to it, then inference should not happen and the chatbot should reuse the prior response, thus improving response times. <span style="color:red">**[10 marks]**</span>
# 
# 4. You can only use langchain components but you may create as many chains, retrievers, prompt templates, etc as you want.
# 
# 5. You may use a different document loader or LLM if you prefer.
# 
# 6. You may create as many helper functions as needed.

# %%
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
        papers_dir = r"C:\Users\Salaar Masood\OneDrive - Higher Education Commission\LLM (CS6303)\Assignments\Assignment 1\CS6303_PA1\papers"
        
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


# %% [markdown]
# ### Testing your ResearchChatbot
# 
# Create an instance of your chatbot in the cell below. Showcase all the functionalities of your chatbot below by asking it various types of questions and printing the generated responses. <span style="color:red">**[5 marks]**</span>

# %%
bot = ResearchChatbot()

bot.load_papers() 

bot.store_papers()

# query = "Can you give a high level overview of the paper 'Can Foundation Models Perform Zero-Shot Task Specification For Robot Manipulation?'"
# query = "Can you provide an overview of the research findings and contributions from the paper Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing"
query = "what is the largest insect?"
# query = "Please provide me with information about the `Artificial Intelligence` topic from Wikipedia"

# query = "What are the main contributions of the paper 'Can Foundation Models Perform Zero-Shot Task Specification For Robot Manipulation?'"


# give a queries list which has general questions:
# queries = ["what is the largest mammal", "what is the theory of relativity", "what is the biggest insect"]
# queries = ["Please provide me with information about the `Artificial Intelligence` topic from Wikipedia", "Please provide me with information about the `Terrorism` topic from Wikipedia", "Please provide me with information about the `Video games` topic from Wikipedia", "Please provide me with information about the `Insects` topic from Wikipedia", "Please provide me with information about the `Quantum Computing` topic from Wikipedia"]
# queries = ["Can you provide an overview of the research findings and contributions from the paper 'Can Foundation Models Perform Zero-Shot Task Specification For Robot Manipulation?'", "Can you provide an overview of the research findings and contributions from the paper Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing"]


# example to check if memory is working correctly:
# queries = ["What is AI?", "Can you please summarize the research findings and contributions of the paper 'Can Foundation Models Perform Zero-Shot Task Specification For Robot Manipulation?'"]
# queries = ["Can you provide an overview of the research findings and contributions from the paper 'Can Foundation Models Perform Zero-Shot Task Specification For Robot Manipulation?'", "Could you please summarize your previous answer"]
# example to check if caching is working correctly:
# queries = ["what is AI", "what is AI"]
# queries = ["Please provide me with information about the `Artificial Intelligence` topic from Wikipedia", "Please provide me with information about the `Artificial Intelligence` topic from Wikipedia"]
# queries = ["Can you provide an overview of the research findings and contributions from the paper 'Can Foundation Models Perform Zero-Shot Task Specification For Robot Manipulation?'", "Can you provide an overview of the research findings and contributions from the paper 'Can Foundation Models Perform Zero-Shot Task Specification For Robot Manipulation?'"]

# for query in queries:
response = bot.generate(query)
print(f"Query: {query}\nResponse: {response}\n")


# %% [markdown]
# ## 3. Creating a User Interface with Streamlit
# 
# While you are working on your chatbot, you may use the provided code in `<RollNumber>_interface.py` in order to interact with your research assistant chatbot in a typical conversational frontend. To do so, copy the `ResarchChatbot` class in it's current state to `<RollNumber>_interface.py`, navigate to the directory in a terminal and run `python -m streamlit run <RollNumber>_interface.py`. Streamlit will open an interface for your chatbot in your browser.

# %% [markdown]
# ## Congratulations!
# 
# You have taken a dive into learning how to use LangChain to make RAG ChatBots, give yourself a pat on the back. :)


