# streamlit_app.py
import streamlit as st
import sympy as sp
import pandas as pd

st.set_page_config(page_title="Taylor Polynomial (Symbolic)", page_icon="🧮", layout="centered")

st.title("🧮 Taylor Polynomial (Symbolic, 1 Variable)")

st.write(
    "Enter a function of one variable **x**, a center **a**, and degree **n**. "
    "The app shows the full Taylor polynomial (no sigma), and, if a point **x₀** is provided, "
    "evaluates the polynomial at **x₀** for each degree 1..n along with the exact value f(x₀)."
)

x = sp.symbols('x')

# ---- Inputs ----
col1, col2 = st.columns(2)
with col1:
    f_str = st.text_input("f(x)", value="x**6", help="Use SymPy syntax, e.g., x**6, sin(x), exp(x), ln(x)")
with col2:
    n = st.number_input("Degree n (natural number)", min_value=0, max_value=50, value=4, step=1)

col3, col4 = st.columns(2)
with col3:
    a = st.number_input("Center a", value=1.0, help="Expand around x = a")
with col4:
    use_x0 = st.checkbox("Evaluate at a point x₀")
    x0 = None
    if use_x0:
        x0 = st.number_input("x₀ (evaluation point)", value=1.2)

# ---- Parse function ----
parse_error = None
f = None
try:
    # Safe parse with only 'x' allowed
    f = sp.sympify(f_str, locals={"x": x})
    # Ensure it's actually a function of x
    if not f.free_symbols.issubset({x}):
        parse_error = "The function must depend only on the variable x."
except Exception as e:
    parse_error = f"Could not parse function: {e}"

if parse_error:
    st.error(parse_error)
    st.stop()

# ---- Build Taylor terms ----
terms = []
for k in range(n + 1):
    dk = sp.diff(f, x, k)
    try:
        dk_at_a = sp.simplify(dk.subs(x, a))
    except Exception:
        dk_at_a = dk.subs(x, a)
    term = sp.simplify(dk_at_a / sp.factorial(k)) * (x - a) ** k
    terms.append(term)

P_n = sp.simplify(sp.Add(*terms))

# ---- Display: General sigma form and full polynomial ----
with st.expander("General Taylor formula (reference)", expanded=False):
    k = sp.symbols('k', integer=True, nonnegative=True)
    sigma_expr = sp.summation(sp.diff(f, x, k).subs(x, a) / sp.factorial(k) * (x - a) ** k, (k, 0, n))
    st.latex(r"""\displaystyle T_n(x) = \sum_{k=0}^{n} \frac{f^{(k)}(a)}{k!} (x-a)^k\quad\text{with}\quad f^{(k)}(a)=\left.\frac{d^k f}{dx^k}\right|_{x=a}""")
    st.write("For your specific inputs, the polynomial below is expanded into full length (no sigma).")

st.subheader("Full Taylor polynomial (no sigma)")
st.latex(sp.latex(sp.together(P_n)))

with st.expander("Expanded in powers of x (optional)"):
    st.latex(sp.latex(sp.expand(P_n)))

# ---- Optional numeric evaluations at x0 for degrees 1..n ----
if use_x0:
    st.subheader("Evaluation at x₀ for degrees 1..n and exact f(x₀)")

    f_x0_exact = sp.simplify(f.subs(x, x0))
    f_x0_float = sp.N(f_x0_exact)

    rows = []
    for m in range(1, n + 1):
        P_m = sp.simplify(sp.Add(*terms[: m + 1]))
        Pm_x0_exact = sp.simplify(P_m.subs(x, x0))
        Pm_x0_float = sp.N(Pm_x0_exact)
        rows.append({
            "n": m,
            "T_n(x₀) exact": sp.latex(Pm_x0_exact),
            "T_n(x₀) numeric": float(Pm_x0_float)
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)

    st.markdown("**Exact f(x₀):**")
    st.latex(sp.latex(f_x0_exact))
    st.markdown("**Numeric f(x₀):** ")
    st.write(float(f_x0_float))

with st.expander("Derivatives at a (f^{(k)}(a))"):
    deriv_rows = []
    for k in range(n + 1):
        dk = sp.diff(f, x, k)
        deriv_rows.append((k, sp.latex(sp.simplify(dk.subs(x, a)))))
    st.write(" ".join([f"$k={k}:\;{val}$" for k, val in deriv_rows]))

st.caption("Built with SymPy for exact math and LaTeX output. Examples: f(x)=x**6, a=1, n=4; f(x)=sin(x), a=0, n=5; f(x)=exp(x), a=0, n=6.")

# ---- requirements.txt ----
# streamlit
# sympy
# pandas
