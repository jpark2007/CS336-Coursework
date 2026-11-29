from train_bpe import merge 
class Tokenizer:
    
    def __init__(self, vocab, merges, special_tokens = None):
        self.vocab  = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        self.pairPos = {}
        for index, merge in enumerate(merges):
            self.pairPos[merge] = index
        
        self.bytestoID = {}
        for Ids, vocabbytes in self.vocab.items():
            self.bytestoID[vocabbytes] = Ids
            
        
    def encode(text):
        i=0
        textbytes = list(text.encode("utf-8"))
        uncodedText = []
        for a in range(len(textbytes)):
            uncodedText.append(bytes([textbytes[a]]))
        
        
        while i < len(uncodedText):
            possibleMerges = set()        
            for k in range(len(uncodedText)):
                possibleMerges.add((uncodedText[k], uncodedText[k+1]))
            
            soonestMergePair = min(possibleMerges, key=lambda p: self.pairPos.get(p, float("inf")))
            
            if self.pairPos.get(soonestMergePair) != None:  
                uncodedText = merge(uncodedText, self.bytestoID[soonestMergePair], soonestMergePair)
        
        
        