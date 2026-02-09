Emergent Superfluid Warp Simulations

This repository contains toy numerical simulations that explore an emergent-medium interpretation of warp propulsion. The code accompanies the manuscript:

> **“Emergent Superfluid Spacetime and the Medium-Based Interpretation of Warp Propulsion” – Kyle L.T. Burgess (2025)**

In this framework, spacetime and gravity are treated as large-scale, emergent behaviors of a deeper superfluid-like vacuum medium. Warp is modeled as controlled engineering of flows, bubbles, or vortices in that medium.

## Contents

- `superfluid_warp_sim1.py`  
  2D simulation of a complex superfluid-like field \(\Phi(x,y,t)\) with a logarithmic nonlinearity and a time-dependent, warp-bubble-like external potential on a periodic grid. This script is intended as a minimal illustration of how a driven region of the medium can build up a highly ordered, high-energy configuration and then undergo a rapid, coherent reconfiguration.

- `superfluid_warp_sim2.py`  
  Variant of the first simulation exploring different parameter choices and envelope behavior.

- `superfluid_warp_sim3.py`  
  Additional exploratory run with modified medium or driving parameters.

(Only `superfluid_warp_sim1.py` is required to reproduce the qualitative behavior discussed in the paper.)

## Physical Picture

The simulations implement a Schrödinger-type evolution equation for \(\Phi(x,y,t)\), including:

- Kinetic term (Laplacian)
- Logarithmic self-interaction term
- Time-dependent external potential representing a “warp-bubble-like” drive

Within this emergent-medium picture, the **warp entropy apex point (WEAP)** is defined as the critical transition between:

1. A highly energized, ordered-medium configuration in the driven region, and  
2. Its rapid, directed release into a warp-like flow that launches a disturbance into the surrounding vacuum.

The behavior seen in `superfluid_warp_sim1.py` is offered as a toy-model illustration of this WEAP concept.

## Requirements

- Python 3.x  
- `numpy`  
- `matplotlib`

Install (for example):

```bash
pip install numpy matplotlib
