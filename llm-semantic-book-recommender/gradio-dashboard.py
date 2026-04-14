import pandas as pd
import numpy as np
import random
from collections import Counter
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.embeddings import FakeEmbeddings
from langchain_chroma import Chroma

import gradio as gr

load_dotenv()

books = pd.read_csv("books_with_emotions.csv")
books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
books["large_thumbnail"] = np.where(books["large_thumbnail"].isna(), "cover-not-found.jpg", books["large_thumbnail"])
np.random.seed(42)
books["price"] = np.random.uniform(9.99, 39.99, len(books)).round(2)

with open("tagged_description.txt", "r") as f:
    documents = [Document(page_content=line.strip(), metadata={"source": "tagged_description.txt"}) for line in f if line.strip()]
db_books = Chroma.from_documents(documents, FakeEmbeddings(size=1536))

categories = ["All"] + sorted(books["simple_categories"].unique())
tones = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

def retrieve_semantic_recommendations(query: str, category: str = None, tone: str = None, initial_top_k: int = 50, final_top_k: int = 16) -> pd.DataFrame:
    recs = db_books.similarity_search(query, k=initial_top_k)
    books_list = [int(rec.page_content.strip('"').split()[0]) for rec in recs]
    book_recs = books[books["isbn13"].isin(books_list)].head(initial_top_k)
    
    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category].head(final_top_k)
    else:
        book_recs = book_recs.head(final_top_k)
        
    if tone == "Happy":
        book_recs.sort_values(by="joy", ascending=False, inplace=True)
    elif tone == "Surprising":
        book_recs.sort_values(by="surprise", ascending=False, inplace=True)
    elif tone == "Angry":
        book_recs.sort_values(by="anger", ascending=False, inplace=True)
    elif tone == "Suspenseful":
        book_recs.sort_values(by="fear", ascending=False, inplace=True)
    elif tone == "Sad":
        book_recs.sort_values(by="sadness", ascending=False, inplace=True)
        
    return book_recs

current_book_search_results = []
def recommend_books(query: str, category: str, tone: str):
    recommendations = retrieve_semantic_recommendations(query, category, tone)
    global current_book_search_results
    current_book_search_results = []
    
    for _, row in recommendations.iterrows():
        desc = str(row["description"])
        truncated_desc = " ".join(desc.split()[:30]) + "..."
        authors = str(row["authors"]).replace(";", ", ")
        current_book_search_results.append({
            "id": row["isbn13"], 
            "name": row["title"], 
            "price": row["price"], 
            "image": row["large_thumbnail"],
            "authors": authors,
            "desc": truncated_desc
        })


products_db = [
    {"id": "e1", "name": "Wireless Noise-Canceling Headphones", "price": 199.99, "category": "Electronics", "image": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=800"},
    {"id": "e2", "name": "Smartphone Pro 256GB", "price": 899.99, "category": "Electronics", "image": "https://images.unsplash.com/photo-1511707171634-5f897ff02aa9?w=800"},
    {"id": "e3", "name": "Smartwatch V2", "price": 249.99, "category": "Electronics", "image": "https://images.unsplash.com/photo-1546868871-7041f2a55e12?w=800"},
    {"id": "e4", "name": "Gaming Laptop 16 inch", "price": 1299.99, "category": "Electronics", "image": "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=800"},
    {"id": "c1", "name": "Classic Cotton T-Shirt", "price": 24.99, "category": "Clothing", "image": "https://images.unsplash.com/photo-1521572163474-6864f9cf17ab?w=800"},
    {"id": "c2", "name": "Denim Jacket", "price": 79.99, "category": "Clothing", "image": "https://images.unsplash.com/photo-1576995853123-5a10305d93c0?w=800"},
    {"id": "c3", "name": "Running Sneakers", "price": 119.99, "category": "Clothing", "image": "https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=800"},
    {"id": "c4", "name": "Winter Parka Coat", "price": 159.99, "category": "Clothing", "image": "https://images.unsplash.com/photo-1551028719-00167b16eac5?w=800"},
]

users_db = {
    "admin": {"password": "adminpassword", "role": "admin"},
    "user": {"password": "userpassword", "role": "user"}
}

def make_add_home_fn(idx):
    def _add(state):
        if idx < len(products_db):
            prod = products_db[idx]
            state["cart"].append({"name": prod["name"], "price": prod["price"]})
            return state, f"✅ Added '{prod['name']}' to cart!"
        return state, "Error"
    return _add

def make_add_book_fn(idx):
    def _add(state):
        if idx < len(current_book_search_results):
            b = current_book_search_results[idx]
            state["cart"].append({"name": b["name"], "price": b["price"]})
            return state, f"✅ Added '{b['name']}' to cart!"
        return state, "Error"
    return _add


with gr.Blocks() as dashboard:
    user_state = gr.State({"logged_in": False, "role": None, "username": None, "cart": []})
    
    with gr.Column(visible=True, elem_id="login_section") as login_section:
        gr.Markdown("# 🛒 Welcome to Semantic E-Commerce")
        gr.Markdown("Please login to continue.")
        with gr.Row():
            with gr.Column(scale=1):
                login_user = gr.Textbox(label="Username", placeholder="(Use 'admin' or 'user')")
                login_pass = gr.Textbox(label="Password", type="password", placeholder="(Use 'adminpassword' or 'userpassword')")
                login_btn = gr.Button("Login", variant="primary")
                login_msg = gr.Markdown("")
        gr.Markdown("### Accounts available:\n- **Admin**: admin / adminpassword\n- **User**: user / userpassword")

    with gr.Column(visible=False, elem_id="main_app") as main_app:
        with gr.Row():
            welcome_msg = gr.Markdown("## Welcome!")
            logout_btn = gr.Button("Logout", variant="stop", size="sm")

        with gr.Tabs() as main_tabs:
            
            with gr.Tab("🏠 Home Store"):
                gr.Markdown("### Electronics & Clothing")
                home_msg = gr.Markdown("")
                
                home_cols = []
                home_imgs = []
                home_titles = []
                home_prices = []
                home_btns = []
                
                with gr.Row():
                    for i in range(16):
                        visible = (i < len(products_db))
                        p = products_db[i] if visible else None
                        with gr.Column(visible=visible) as col:
                            img = gr.Image(value=p["image"] if p else None, interactive=False, show_label=False, height=200)
                            title = gr.Markdown(f"#### {p['name']}" if p else "")
                            price = gr.Markdown(f"**${p['price']}**" if p else "")
                            btn = gr.Button("🛒 Add to Cart", variant="primary")
                            
                            home_cols.append(col)
                            home_imgs.append(img)
                            home_titles.append(title)
                            home_prices.append(price)
                            home_btns.append(btn)

            # TAB 2: Book Recommender
            with gr.Tab("📚 AI Book Recommendations"):
                with gr.Row():
                    user_query = gr.Textbox(label="Describe the book you want:", placeholder="e.g., A story about forgiveness")
                    category_dropdown = gr.Dropdown(choices=categories, label="Category", value="All")
                    tone_dropdown = gr.Dropdown(choices=tones, label="Tone", value="All")
                    search_btn = gr.Button("Search Books")
                
                book_msg = gr.Markdown("")
                
                book_cols = []
                book_imgs = []
                book_titles = []
                book_prices = []
                book_authors = []
                book_btns = []
                
                for row_idx in range(4): 
                    with gr.Row():
                        for col_idx in range(4): 
                            i = row_idx * 4 + col_idx
                            with gr.Column(visible=False) as col:
                                img = gr.Image(interactive=False, show_label=False, height=250)
                                title = gr.Markdown("")
                                authors = gr.Markdown("")
                                price = gr.Markdown("")
                                btn = gr.Button("🛒 Add to Cart", variant="primary")
                                
                                book_cols.append(col)
                                book_imgs.append(img)
                                book_titles.append(title)
                                book_authors.append(authors)
                                book_prices.append(price)
                                book_btns.append(btn)

            with gr.Tab("🛒 Shopping Cart"):
                cart_grid = gr.Dataframe(headers=["Product Name", "Price"], interactive=False)
                cart_total = gr.Markdown("### Total: $0.00")
                refresh_cart_btn = gr.Button("🔄 Refresh Cart", variant="secondary")
                
                checkout_btn = gr.Button("💳 Process Payment", variant="primary")
                checkout_status = gr.Markdown("")

            with gr.Tab("⚙️ Admin Panel", visible=False) as admin_tab:
                gr.Markdown("### Add New Product")
                with gr.Row():
                    with gr.Column():
                        new_prod_name = gr.Textbox(label="New Product Name")
                        new_prod_price = gr.Number(label="Price")
                        new_prod_cat = gr.Dropdown(["Electronics", "Clothing"], label="Category", value="Electronics")
                        new_prod_img = gr.Textbox(label="Image URL", value="https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=800")
                        add_product_btn = gr.Button("Add Mock Product")
                        admin_msg = gr.Markdown("")

    for i in range(16):
        home_btns[i].click(make_add_home_fn(i), inputs=[user_state], outputs=[user_state, home_msg])
        book_btns[i].click(make_add_book_fn(i), inputs=[user_state], outputs=[user_state, book_msg])

    def process_login(user, pwd, state):
        if user in users_db and users_db[user]["password"] == pwd:
            role = users_db[user]["role"]
            state.update({"logged_in": True, "role": role, "username": user, "cart": []})
            admin_visible = (role == "admin")
            return (
                state,
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(value=f"## Welcome back, {user}! (Role: {role})"),
                gr.update(visible=admin_visible),
                gr.update(value="Login Successful!")
            )
        return state, gr.update(visible=True), gr.update(visible=False), gr.update(), gr.update(visible=False), gr.update(value="*Invalid username or password*")

    login_btn.click(process_login, inputs=[login_user, login_pass, user_state], outputs=[user_state, login_section, main_app, welcome_msg, admin_tab, login_msg])

    def process_logout(state):
        state.update({"logged_in": False, "role": None, "username": None, "cart": []})
        return state, gr.update(visible=True), gr.update(visible=False), gr.update(value="")
    
    logout_btn.click(process_logout, inputs=[user_state], outputs=[user_state, login_section, main_app, login_msg])

    def wrap_book_search(q, c, t):
        recommend_books(q, c, t)
        outs = []
        res_len = len(current_book_search_results)
        
        for i in range(16): outs.append(gr.update(visible=i < res_len))
        for i in range(16): outs.append(gr.update(value=current_book_search_results[i]["image"] if i < res_len else None))
        for i in range(16): outs.append(gr.update(value=f"#### {current_book_search_results[i]['name']}" if i < res_len else ""))
        for i in range(16): outs.append(gr.update(value=f"*{current_book_search_results[i]['authors']}*" if i < res_len else ""))
        for i in range(16): outs.append(gr.update(value=f"**${current_book_search_results[i]['price']}**" if i < res_len else ""))
        return tuple(outs)

    search_btn.click(wrap_book_search, inputs=[user_query, category_dropdown, tone_dropdown], outputs=[*book_cols, *book_imgs, *book_titles, *book_authors, *book_prices])

    def view_cart(state):
        cart_items = state.get("cart", [])
        if len(cart_items) == 0:
            return pd.DataFrame([["Cart is empty", ""]], columns=["Product Name", "Price"]), "### Total: $0.00", ""
        
        counts = Counter([item["name"] for item in cart_items])
        price_map = {item["name"]: item["price"] for item in cart_items}
        
        df_data = []
        total = 0
        for name, qty in counts.items():
            base_price = price_map[name]
            item_total = base_price * qty
            total += item_total
            display_name = f"{name} x{qty}" if qty > 1 else name
            df_data.append((display_name, f"${item_total:.2f}"))
            
        df = pd.DataFrame(df_data, columns=["Product Name", "Price"])
        return df, f"### Total: ${total:.2f}", ""

    refresh_cart_btn.click(view_cart, inputs=[user_state], outputs=[cart_grid, cart_total, checkout_status])

    def process_payment(state):
        cart_items = state.get("cart", [])
        if len(cart_items) == 0:
            return state, gr.update(), gr.update(), "Error: Your cart is totally empty!"
            
        total = sum(item["price"] for item in cart_items)
        import time
        time.sleep(1)
        state["cart"] = []
        return state, pd.DataFrame(columns=["Product Name", "Price"]), "### Total: $0.00", f"✅ Success! Your credit card was charged **${total:.2f}** for {len(cart_items)} items."

    checkout_btn.click(process_payment, inputs=[user_state], outputs=[user_state, cart_grid, cart_total, checkout_status])

    def admin_add_product(name, price, cat, img):
        if not name or price <= 0 or len(products_db) >= 16:
            return "Cannot add product.", *[gr.update()]*64
            
        new_prod = {"id": f"x{len(products_db)+1}", "name": name, "price": price, "category": cat, "image": img}
        products_db.append(new_prod)
        
        outs = ["Successfully added!"]
        res_len = len(products_db)
        
        for i in range(16): outs.append(gr.update(visible=i < res_len))
        for i in range(16): outs.append(gr.update(value=products_db[i]["image"] if i < res_len else None))
        for i in range(16): outs.append(gr.update(value=f"#### {products_db[i]['name']}" if i < res_len else ""))
        for i in range(16): outs.append(gr.update(value=f"**${products_db[i]['price']}**" if i < res_len else ""))
        return tuple(outs)

    add_product_btn.click(admin_add_product, inputs=[new_prod_name, new_prod_price, new_prod_cat, new_prod_img], outputs=[admin_msg, *home_cols, *home_imgs, *home_titles, *home_prices])

if __name__ == "__main__":
    dashboard.launch(theme=gr.themes.Glass())