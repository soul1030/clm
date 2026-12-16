import re
import html
import unicodedata

def clean_text(text: str, chunk_size_chars: int = 1024, **kwargs) -> str:
    """
    言語モデルの事前学習およびファイントゥーニングに最適化された、
    高度なテキスト・クレンジング処理を行います。
    Wikipediaの見出し記号 (=, ==, === 等) やテンプレート、各種ノイズを除去します。
    """
    if not text:
        return ""
    
    # 1. HTML実体参照（&amp;, &nbsp;, &lt; など）を標準テキストにデコード
    text = html.unescape(text)
    
    # 2. Unicode正規化 (NFKC)
    text = unicodedata.normalize('NFKC', text)
    
    # 3. 制御文字の除去 (改行 \n とタブ \t は保持)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    
    # 4. Wikipedia / Wikitext特有のノイズおよびマークアップ除去
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL)
    text = re.sub(r'<ref[^>]*/>', '', text)
    
    # Wikipedia テンプレート {{...}} の削除 (最大3回ネスト解除)
    for _ in range(3):
        text = re.sub(r'\{\{[^{}]*\}\}', '', text)
        
    # 画像・カテゴリリンクの削除
    text = re.sub(r'\[\[(?:File|Image|Category):[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    
    # Wikiリンクの表示文字への統一 ([[リンク先|表示名]] -> 表示名)
    text = re.sub(r'\[\[(?:[^|\]]*\|)?([^\]]+)\]\]', r'\1', text)
    
    # Wikitext特有のエスケープ置換トークンを元の記号へ復元
    text = text.replace(' @-@ ', '-').replace(' @,@ ', ',').replace(' @.@ ', '.')
    
    # 4.7. Wikipedia 見出し記号 (=, ==, === 等) の除去
    # 例: "=== 見出し ===" や "= タイトル =" から周囲の等号マークを除去して見出し文字列のみを自然に抽出
    text = re.sub(r'^\s*={1,6}\s*(.*?)\s*={1,6}\s*$', r'\1', text, flags=re.MULTILINE)
    
    # 装飾用記号やテーブル構造の除去
    text = re.sub(r"'''+", "", text)
    text = re.sub(r"''+", "", text)
    text = re.sub(r"^\|\+.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\{\|.*?\|\}", "", text, flags=re.DOTALL)

    # 5. 汎用的なHTML/XMLタグの除去
    text = re.sub(r'<[^>]+>', '', text)
    
    # 6. 句読点や括弧周りの不自然な空白整理
    text = re.sub(r'\s+([,.?!:;])', r'\1', text)
    text = re.sub(r'\(\s+', '(', text)
    text = re.sub(r'\s+\)', ')', text)
    
    # 7. 空白の圧縮 (\n は保持)
    text = re.sub(r'[ \t]+', ' ', text)
    
    # 8. 空行の圧縮 (3行以上の連続改行を2行へ)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # 9. ゼロ幅スペースの削除
    text = text.replace('\u200b', '')
    
    return text.strip()