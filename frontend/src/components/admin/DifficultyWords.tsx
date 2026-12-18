import { List, Datagrid, TextField, NumberField, EditButton, Create, Edit, SimpleForm, TextInput, NumberInput } from 'react-admin';

export const DifficultyWordList = () => (
    <List>
        <Datagrid rowClick="edit">
            <TextField source="id" label="ID" />
            <TextField source="word" label="Слово" />
            <NumberField source="difficulty_mod" label="Модификатор" />
            <EditButton />
        </Datagrid>
    </List>
);

export const DifficultyWordCreate = () => (
    <Create>
        <SimpleForm>
            <TextInput source="word" label="Слово (например, plyo)" required fullWidth />
            <NumberInput source="difficulty_mod" label="Модификатор (например, 1.5)" required fullWidth />
        </SimpleForm>
    </Create>
);

export const DifficultyWordEdit = () => (
    <Edit>
        <SimpleForm>
            <TextInput source="id" disabled />
            <TextInput source="word" label="Слово" required fullWidth />
            <NumberInput source="difficulty_mod" label="Модификатор" required fullWidth />
        </SimpleForm>
    </Edit>
);