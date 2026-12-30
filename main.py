from dotenv import load_dotenv # root file jaha pe run kare ha
from fastapi import FastAPI # Backend 
from pydantic import BaseModel,Field # basmodel 

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnablePassthrough

load_dotenv()

app = FastAPI(
    title= "Simple RAG with Fastapi",
    description="Basic pdf rag pipeline exposed via rest api"
)

class QueryRequest(BaseModel):
    question:str = Field(...,description="User query",min_length=2)


class AnswerResponse(BaseModel):
    status:str 
    result:str 


pdf_path = "data/sample.pdf"

loader = PyPDFLoader(pdf_path)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50
)

chunks = splitter.split_documents(docs)

embedding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
    )

vectorstore = InMemoryVectorStore.from_documents(
    chunks,embedding=embedding
)

retriever = vectorstore.as_retriever(
    search_kwargs = {"k":3}
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

llm = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite"
    )

prompt = ChatPromptTemplate.from_messages(
    [
        ("system","generate the reponse based on the context only "),
        ("human","question : {question}\ncontext : {context}")
    ]
)

parser = StrOutputParser()

# Creating chain
rag_chain = { "question": RunnablePassthrough(),"context": retriever | format_docs } | prompt | llm | parser  

# query = input("Input you query")
# response = rag_chain.invoke(query)
# print(response)

# end point reg
@app.post("/ask",response_model=AnswerResponse)
def ask_question(req:QueryRequest):
  answer = rag_chain.invoke(req.question)
  return AnswerResponse(status="sucess 200",result= answer)