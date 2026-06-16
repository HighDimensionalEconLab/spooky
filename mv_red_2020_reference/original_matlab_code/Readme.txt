

	                        
	                                                            
------------------------------------------------------------------------
       Files for Lab on FiPit Method by Mendoza-Villalvazo (RED 2020)                    
------------------------------------------------------------------------

MAIN FOLDER:
------------

Lab1Slides:		PDF file with the slides use for presentation of this material

MendozaVillalvazoRED2020:	PDF of Mendoza-Villalvazo (RED 2020) 

MendozaVillalvazoUsrGuide: 	PDF of Appendix/Users Guide of Mendoza-Villalvazo (RED 2020)


FiPIT FOLDER (Matlab codes):  
-----------------------------

mainFiPItNew:		Main Matlab code that solves model with and without collateral constraint

script1_Moments:	Computes long-run moments

script2_PolicyPlot:	Creates plots of decision rules and pricing function

script3_Simulation:	Computes time-series simulation

script4_TableDiffAmpl:	Computes Sudden Stops Probs. and Amplification Coefficients


MFiles FOLDER (Matlab codes called by codes in FiPiT folder):
------------------------------------------------------------

fMarkov:	Generates time-series simulation of a Markov process

fBiLinearInterpolation:	Generates bilinear interpolation (faster than Matlab's "interp")

fFiPIt_Cons: 	Generates consumption decision rule that solves Euler equation using FiPIt

fFiPIt_EulerError:	Computes Euler equation errors

fFiPIt_MuBond:		Computes Lagrange multiplier of ad-hoc debt limit in RBC model

fFiPIt_MuHat:		Used with nonlinear solver to solve for multplier of credit constraint

fFiPIt_PriceK:		Computes price of capital from capital Euler equation using FiPIt





