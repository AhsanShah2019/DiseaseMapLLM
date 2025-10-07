import networkx as nx
from openai import OpenAI
import json
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.tools import StructuredTool
from pydantic import BaseModel

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

element_data = []
interaction_data = []


# Open and read the file
with open('D:\\Uni\\Smart Computing\\AIR_Data\\Elements.txt', 'r') as file:
    # Get the first line with column names
    columns = file.readline().strip().split('\t')  # Use correct delimiter

    # Read each line and create a dict
    for line in file:
        values = line.strip().split('\t')
        entry = dict(zip(columns, values))
        element_data.append(entry)


# Open and read the file
with open('D:\\Uni\\Smart Computing\\AIR_Data\\Interactions.txt', 'r') as file:
    # Get the first line with column names
    columns = file.readline().strip().split('\t')  # Use correct delimiter

    # Read each line and create a dict
    for line in file:
        values = line.strip().split('\t')
        entry = dict(zip(columns, values))
        interaction_data.append(entry)

# Preview the data
# print(element_data[:3])
# print(interaction_data[:3])

import networkx as nx

# Creating a directed graph
G = nx.DiGraph()

# Adding each molecule as a node to the graph
for molecule in element_data:
    name = molecule.get('Name')
    if name:  # only add if name is not None or empty
        G.add_node(name, **molecule)

# Adding edges based on interaction data
for interaction in interaction_data:
    source = interaction['Source']
    target = interaction['Target']

    # Adding nodes if they were missing
    if source not in G:
        G.add_node(source)
    if target not in G:
        G.add_node(target)

    # Adding edge with its attributes
    G.add_edge(source, target, **interaction)

# Optional: check graph size
print(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")



# ----------------------------
# Functions
# ----------------------------

def find_shortest_path(source: str, target: str) -> dict:
    try:
        path = nx.shortest_path(G, source=source, target=target)
        return {"path": path, "message": f"{source} influences {target} through: {' → '.join(path)}"}
    except nx.NetworkXNoPath:
        return {"path": [], "message": f"No known interaction path from {source} to {target}."}
    except nx.NodeNotFound as e:
        return {"path": [], "message": str(e)}

def get_direct_neighbors(molecule: str) -> list:
    try:
        return list(G.successors(molecule))
    except nx.NetworkXError:
        return f"Molecule '{molecule}' not found in the graph."

def get_upstream_regulators(molecule: str) -> list:
    try:
        return list(G.predecessors(molecule))
    except nx.NetworkXError:
        return f"Molecule '{molecule}' not found in the graph."

def get_downstream_targets(molecule: str) -> list:
    try:
        return list(G.successors(molecule))
    except nx.NetworkXError:
        return f"Molecule '{molecule}' not found in the graph."

def check_direct_interaction(molecule1: str, molecule2: str) -> bool:
    return G.has_edge(molecule1, molecule2)

def get_path_length(source: str, target: str) -> str:
    try:
        return str(nx.shortest_path_length(G, source=source, target=target))
    except nx.NetworkXNoPath:
        return f"No path found between {source} and {target}."
    except nx.NodeNotFound as e:
        return str(e)

def get_interaction_type(source: str, target: str) -> str:
    if G.has_edge(source, target):
        return G[source][target].get("interaction", "Unknown")
    else:
        return f"No direct interaction between {source} and {target}."

# ----------------------------
# Define Pydantic Schemas
# ----------------------------

class PathInput(BaseModel):
    source: str
    target: str

class MoleculeInput(BaseModel):
    molecule: str

class TwoMoleculesInput(BaseModel):
    molecule1: str
    molecule2: str

# ----------------------------
# Wrap Tools
# ----------------------------

tools = [
    StructuredTool.from_function(
        func=find_shortest_path,
        name="find_shortest_path",
        description="Finds the shortest molecular interaction pathway between two molecules.",
        args_schema=PathInput
    ),
    StructuredTool.from_function(
        func=get_direct_neighbors,
        name="get_direct_neighbors",
        description="Lists all direct neighbors (outgoing interactions) of a molecule.",
        args_schema=MoleculeInput
    ),
    StructuredTool.from_function(
        func=get_upstream_regulators,
        name="get_upstream_regulators",
        description="Finds molecules that directly regulate or influence the given molecule (incoming edges).",
        args_schema=MoleculeInput
    ),
    StructuredTool.from_function(
        func=get_downstream_targets,
        name="get_downstream_targets",
        description="Finds molecules that are directly influenced by the given molecule (outgoing edges).",
        args_schema=MoleculeInput
    ),
    StructuredTool.from_function(
        func=check_direct_interaction,
        name="check_direct_interaction",
        description="Checks if there is a direct interaction between two molecules.",
        args_schema=TwoMoleculesInput
    ),
    StructuredTool.from_function(
        func=get_path_length,
        name="get_path_length",
        description="Finds the number of steps in the shortest pathway between two molecules.",
        args_schema=PathInput
    ),
    StructuredTool.from_function(
        func=get_interaction_type,
        name="get_interaction_type",
        description="Gets the type of direct interaction (activation, inhibition, etc.) between two molecules.",
        args_schema=PathInput
    ),
]

# ----------------------------
# LLM + Agent
# ----------------------------



llm = ChatOpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY)

agent = create_openai_functions_agent(llm=llm, tools=tools)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# ----------------------------
# Example Query
# ----------------------------
response = agent.run("How does NOX1 influence VEGFA?")
print(response)


# Step	Description
# 1.	User asks a question
# 2.	GPT decides to call a function
# 3.	You run that function (like finding a path in a graph)
# 4.	You send GPT the result via the "tool" role
# 5.	GPT replies with a final, full explanation using the result




# SAMPLE QUESTIONS


# find_shortest_path(source, target)

# "How does TP53 influence BAX?"
# What is the path from EGFR to MYC?"
# "Show the shortest interaction route from AKT1 to mTOR."


# get_direct_neighbors(graph, molecule)

# "Which molecules are directly influenced by TP53?"
# "List all direct targets of MAPK1."
# "What are the downstream neighbors of IL6?"


# get_upstream_regulators(graph, molecule)

# "Who regulates BCL2?"
# "Which molecules act upstream of CDK2?"
# "What are the inputs to CASP3?"


# get_downstream_targets(graph, molecule)

# (Same as direct neighbors; can alias if needed)
# "What does TNF affect directly?"
# "List downstream molecules of JAK2."
# "Which targets are activated by STAT3?"


# check_direct_interaction(graph, molecule1, molecule2)

# "Does TP53 directly interact with MDM2?"
# "Is there a direct link between AKT1 and BAD?"
# "Can IL6 activate STAT3 directly?"


# get_path_length(graph, source, target)

# "What is the distance from TNF to BCL2?"
# "How many steps are between PIK3CA and AKT1?"
# "Is it a short path from EGFR to ERK?"


# get_interaction_type(graph, source, target)

# "What kind of interaction is between TP53 and BAX?"
# "Is the interaction between MDM2 and TP53 inhibitory?"
# "Describe the interaction from MYD88 to IRAK4."

