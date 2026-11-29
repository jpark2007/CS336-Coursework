import regex as re

def get_stats(ids, counts):
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, idx, pair):
    counter = 0
    newids = []
    while(counter < len(ids) - 1):
        if((ids[counter], ids[counter + 1]) == pair):
            newids.append(idx)
            counter +=2
        else:
            newids.append(ids[counter])
            counter+=1
            
    if(counter != len(ids)):
        newids.append(ids[counter])
        
    return newids


def train_encode(str, vocab_size, special_tokens):
    text = open(str, encoding="utf-8").read()
    
     # split on special tokens first so no merge ever crosses one
    if special_tokens:
        split_pat = "|".join(re.escape(t) for t in sorted(special_tokens, key=len, reverse=True))
        chunks = re.split(split_pat, text)
    else:
        chunks = [text]

    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    byte_pretokens = []
    for chunk in chunks:
        for tok in re.findall(PAT, chunk):
            byte_pretokens.append(list(tok.encode("utf-8")))
    
    vocab = {}
    merges = []
    
    #create vocab dict
    for a in range(256):
        vocab[a] = bytes([a])
    
    for i, tok in enumerate(special_tokens):
        vocab[256+i] =tok.encode("utf-8")
    
    #iterate through additional vocab
    for j in range(vocab_size -256 - len(special_tokens)):
        counts = {}
        #get stats for each pretoken (add to counts dict)
        for i in range(len(byte_pretokens)):
            counts = get_stats(byte_pretokens[i], counts)
            
        #find toppair of most occurances being together
        toppair = max(counts, key=lambda p: (counts[p], vocab[p[0]], vocab[p[1]]))
        idx = 256 + len(special_tokens) + j
        
        
        el1 = vocab[toppair[0]]
        el2 = vocab[toppair[1]]
        
        vocab[idx] = el1 + el2
        #add toppair to the merges
        merges.append((el1,el2))
        
        #merge the pretokens so that your bytes are actually merged together (hence the BPE)
        for k in range(len(byte_pretokens)):
            byte_pretokens[k] = merge(byte_pretokens[k], idx, toppair)

    return vocab, merges

def main():
    print(train_encode("data/sampletext.txt", 290, ["</endoftext>"]))
    print(merge([1, 1, 2, 2, 3,5,6,7,8,], 10, (1,1)))


