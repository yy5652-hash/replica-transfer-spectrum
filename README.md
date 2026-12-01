# The subleading and third eigenvalues of the replica transfer matrix of sequentially generated random tensor networks, with consequences for correlation lengths

**Yi Yu**

Zenodo: [doi:10.5281/zenodo.24703197](https://doi.org/10.5281/zenodo.24703197) (version 1.0; all versions: [doi:10.5281/zenodo.24703196](https://doi.org/10.5281/zenodo.24703196))

For independent Haar random isometries $V:\C^D\to\C^d\otimes\C^D$, Haag, Baccari and Styliaris [PRX Quantum 4, 030330 (2023)] introduced a $k!\times k!$ replica transfer matrix $C_k$ indexed by permutations and conjectured that its second largest distinct eigenvalue equals $\mu=d(D^2-1)/(d^2D^2-1)$ with multiplicity $\binom k2$ for every $k\ge2$. We prove this for all integers $d,D\ge2$ and all $k\ge2$; the eigenvalue is semisimple, and the statement holds for the Moore–Penrose (or any generalized-inverse) Weingarten convention at the singular orders $k>dD$. We also identify the next eigenvalue: for every $k\ge4$ it is an explicit algebraic number $\beta(d,D)$ of degree at most two, semisimple with multiplicity $\binom k4$, and every other eigenvalue has modulus strictly below $\beta$. The proof compares each block of the transfer operator, graded by the number of traceless tensor legs, with the moment rates $\eta(s)=\lim_r(\E\|M_r\cdots M_1\|^s)^{1/r}$ of products of the traceless restrictions $M_j$ of the induced channels, and shows that $\log\eta$ is convex and strictly decreasing. The same rates control the mutual information $I_r$ across a gap of $r$ random sites: for a correlated entrance and an informative readout, $\E I_r^q\asymp\eta(2q)^r$ for every real $q>0$, so that $\E I_r\asymp\mu^r$ and $\Var I_r\asymp\beta^r$, and almost surely $\limsup_r r^{-1}\log I_r<\log\mu$. At bond dimension $D=2$ we compute $\eta(s)=\prod_{k\in\mathcal K_d}k/(k+s)$ exactly, which gives the power law $\rho(L_{2q})\sim c_d\,q^{-2(d-1)}$ for the traceless replica blocks, the typical decay rate $\frac1r\log I_r\to-2\sum_{k\in\mathcal K_d}k^{-1}$ (equal to $-7/6$ at $d=D=2$, against $\log(2/5)$ for the mean), a central limit theorem and the exact slow-decay large-deviation rate.

**Files**
- `PAPER_replica.pdf` and `PAPER_replica.tex`
- `anc/`: scripts, recorded outputs and SHA-256 checksums; see `anc/README.md` for the replay command.

**Review.** AI-assisted reviews only. GPT-6 Pro (OpenAI) and a Claude referee (Anthropic) reviewed the release version; their findings were applied in this version, and both confirmed the final changes. **There has been no human peer review.**

**AI use.** Anthropic Claude Code (Claude Opus 5.5) and OpenAI Codex (GPT-6.2) were used for derivations, scripts, checks and writing; OpenAI ChatGPT (GPT-6 Pro) for referee reports and literature checks; DeepSeek for applying the agreed referee edits. The author is responsible for the content.

**License.** The paper and the README files: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The scripts and data in `anc/`: MIT (see `LICENSE`).
